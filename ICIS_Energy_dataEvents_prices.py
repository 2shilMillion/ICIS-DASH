import streamlit as st
import requests
import pandas as pd
import numpy as np
from datetime import datetime, date, time, timedelta
from typing import List, Tuple, Dict, Any

API_BASE_ENERGY = "https://api.icis.com/energy/v1"

st.set_page_config(layout="wide", page_title="ICIS DataEvents Dashboard")

def _make_absolute_url(next_link, api_base=API_BASE_ENERGY):
    if not next_link:
        return None
    if next_link.startswith('http'):
        return next_link
    else:
        # Ensure leading slash
        if not next_link.startswith('/'):
            next_link = '/' + next_link
        return f"{api_base}{next_link}"

def get_bearer_token(client_id, client_secret):
    token_url = 'https://api.icis.com/connect/token'
    payload = {
        'grant_type': 'client_credentials',
        'client_id': client_id,
        'client_secret': client_secret
    }
    headers = {'Content-Type': 'application/x-www-form-urlencoded'}
    r = requests.post(token_url, data=payload, headers=headers)
    r.raise_for_status()
    return r.json()['access_token']

def get_pa_specifications(token, page_size=1000):
    """
    Load priceAssessment specifications from /priceAssessments/specifications
    Returns a list of tuples: (id, name)
    """
    headers = {'Authorization': f'Bearer {token}', 'Accept': 'application/json'}
    url = f"{API_BASE_ENERGY}/priceAssessments/specifications?page[size]={page_size}"
    specs = []
    while url:
        r = requests.get(url, headers=headers)
        r.raise_for_status()
        data = r.json()
        specs.extend(data.get("data", []))
        next_link = data.get('links', {}).get('next')
        url = _make_absolute_url(next_link) if next_link else None
    spec_options = [
        (item['id'], item['attributes'].get('name', f"id:{item['id']}"))
        for item in specs
    ]
    return sorted(spec_options, key=lambda x: x[1].lower())

def fetch_paginated_dataevents(token, spec_ids, created_after, page_size=1000, max_pages=1000):
    headers = {'Authorization': f'Bearer {token}', 'Accept': 'application/json'}
    spec_id_str = ",".join(str(x) for x in spec_ids) if isinstance(spec_ids, (list,tuple)) else str(spec_ids)
    url = (
        f"{API_BASE_ENERGY}/dataEvents"
        f"?filter[specificationId]={spec_id_str}"
        f"&filter[createdAfter]={created_after}"
        f"&page[size]={page_size}"
    )
    all_events = []
    included_objs = []
    pages = 0
    while url and pages < max_pages:
        r = requests.get(url, headers=headers)
        r.raise_for_status()
        data = r.json()
        all_events.extend(data.get('data', []))
        included_objs.extend(data.get('included', []) or [])
        next_link = data.get('links', {}).get('next')
        url = _make_absolute_url(next_link) if next_link else None
        pages += 1
    return all_events, included_objs

def events_to_dataframe(events):
    records = []
    for ev in events:
        attr = ev.get('attributes', {})
        rel = ev.get('relationships', {})
        related_link = None
        try:
            related_link = rel.get('eventResources', {}).get('links', {}).get('related')
        except Exception:
            related_link = None
        records.append({
            'event_id': ev.get('id'),
            'eventType': attr.get('eventType'),
            'eventCreationTime': attr.get('eventCreationTime'),
            'createdForDate': attr.get('createdForDate'),
            'specificationId': attr.get('specificationId'),
            'resourceType': attr.get('resourceType'),
            'related_link': related_link
        })
    df = pd.DataFrame(records)
    if not df.empty:
        df['eventCreationTime'] = pd.to_datetime(df['eventCreationTime'], errors='coerce')
        df['createdForDate'] = pd.to_datetime(df['createdForDate'], errors='coerce')
    return df

def _build_included_lookup(included: List[Dict[str, Any]]) -> Dict[Tuple[str,str], Dict[str,Any]]:
    """
    Builds a lookup mapping (type, id) -> attributes for included objects.
    """
    lookup = {}
    if not included:
        return lookup
    for obj in included:
        t = obj.get('type')
        i = obj.get('id')
        attrs = obj.get('attributes', {}) or {}
        lookup[(t, i)] = attrs
    return lookup

def _flatten_attributes(prefix: str, attrs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten attributes dict into a prefixed dict. Dates are kept as-is.
    """
    return {f"{prefix}{k}": v for k, v in (attrs.items() if isinstance(attrs, dict) else [])}

def fetch_and_normalize_related(token, related_urls: List[Tuple[str,str]], max_calls=200):
    """
    For each (source_event_id, related_link) call the related_link url and:
      - read top-level 'data' entries and flatten their 'attributes' into attr_<name>
      - read 'included' entries and, for any relationships on the data items that reference an included object,
        flatten that included object's attributes into columns named after the relationship (e.g., period_startDate).
      - specifically for 'period' relationship the period attributes will be added using relationship name as prefix
        (period_referenceDate, period_startDate, period_absolutePeriodLabel, etc.)
    Returns a DataFrame of flattened rows.
    """
    headers = {'Authorization': f'Bearer {token}', 'Accept': 'application/json'}
    all_rows = []
    calls = 0
    for src_event_id, rel in related_urls:
        if calls >= max_calls:
            break
        if not rel:
            continue
        url = _make_absolute_url(rel)
        try:
            r = requests.get(url, headers=headers, params=None)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            all_rows.append({
                'source_event_id': src_event_id,
                'fetch_error': str(e),
                'source_url': url
            })
            calls += 1
            continue

        # Build included lookup for this response (type,id) -> attributes
        included = data.get('included') if isinstance(data, dict) else None
        included_lookup = _build_included_lookup(included)

        # If response uses JSON:API 'data' list, normalize each entry
        data_list = data.get('data') if isinstance(data, dict) else None
        if isinstance(data_list, list):
            for item in data_list:
                base = {
                    'source_event_id': src_event_id,
                    'source_url': url,
                    'resource_type': item.get('type'),
                    'resource_id': item.get('id')
                }
                # Flatten attributes into columns (prefix attr_)
                attributes = item.get('attributes') or {}
                base.update(_flatten_attributes("attr_", attributes))

                # Process relationships: if relationship references an included object, pull its attributes
                relationships = item.get('relationships') or {}
                for rel_name, rel_obj in relationships.items():
                    rel_data = rel_obj.get('data')
                    if rel_data is None:
                        continue
                    # Single relationship object
                    if isinstance(rel_data, dict):
                        rid = rel_data.get('id')
                        rtype = rel_data.get('type')
                        included_attrs = included_lookup.get((rtype, rid))
                        if included_attrs:
                            # Flatten included attrs using the relationship name as prefix
                            pref = f"{rel_name}_"
                            base.update(_flatten_attributes(pref, included_attrs))
                            # If relationship points to a period, also add some canonical period columns without the relationship prefix
                            if rtype == 'period':
                                # copy with 'period_' prefix as well for clarity
                                base.update(_flatten_attributes("period_", included_attrs))
                        else:
                            # include the raw id if included attr not available
                            base[f"{rel_name}_id"] = rid
                            base[f"{rel_name}_type"] = rtype
                    # Relationship array
                    elif isinstance(rel_data, list):
                        # For list, attach comma-separated ids and try to attach included values for first element (if present)
                        ids = [x.get('id') for x in rel_data if isinstance(x, dict) and 'id' in x]
                        types = [x.get('type') for x in rel_data if isinstance(x, dict) and 'type' in x]
                        base[f"{rel_name}_ids"] = ",".join(ids) if ids else None
                        # attempt to attach attributes for each referenced included object by index (only if included present)
                        for idx, x in enumerate(rel_data):
                            rid = x.get('id')
                            rtype = x.get('type')
                            included_attrs = included_lookup.get((rtype, rid))
                            if included_attrs:
                                pref = f"{rel_name}_{idx}_"
                                base.update(_flatten_attributes(pref, included_attrs))
                                if rtype == 'period':
                                    base.update(_flatten_attributes(f"period_{idx}_", included_attrs))

                # Attach the relationships raw for debugging/inspection
                base['relationships_raw'] = relationships
                all_rows.append(base)
        else:
            # If API returned a top-level list (not JSON:API), try to normalize
            if isinstance(data, list):
                for item in data:
                    base = {'source_event_id': src_event_id, 'source_url': url, 'resource_type': None, 'resource_id': None}
                    flattened = pd.json_normalize(item).to_dict(orient='records')
                    if isinstance(flattened, list) and flattened:
                        rec = flattened[0]
                        for k, v in rec.items():
                            base[f"attr_{k}"] = v
                    all_rows.append(base)
            else:
                # fallback: include raw JSON (stringified)
                all_rows.append({
                    'source_event_id': src_event_id,
                    'source_url': url,
                    'raw_response': str(data)[:2000]
                })
        calls += 1

    if all_rows:
        df = pd.DataFrame(all_rows)
        # convert period date-like columns to datetimes where possible
        for col in df.columns:
            if col.lower().endswith("date") or col.lower().endswith("referenceDate".lower()):
                try:
                    df[col] = pd.to_datetime(df[col], errors='ignore')
                except Exception:
                    pass
        return df
    else:
        return pd.DataFrame()

# ---- UI ----
with st.sidebar:
    st.title("ICIS dataEvents Dashboard")
    client_id = st.text_input("Client ID")
    client_secret = st.text_input("Client Secret", type='password')
    page_size = st.slider("API page size", min_value=10, max_value=1000, value=1000)
    st.markdown("---")
    st.write("Select a price assessment specification to filter dataEvents by its id and a 'createdAfter' timestamp.")
    st.markdown("createdAfter must be in format YYYYMMDDTHHMMSSZ. Use the date+time pickers below.")

st.header("Data Events Explorer")

if not client_id or not client_secret:
    st.info("Enter Client ID and Client Secret in the sidebar to continue.")
    st.stop()

# Authenticate and load price assessment specifications
try:
    with st.spinner("Authenticating..."):
        token = get_bearer_token(client_id, client_secret)
    with st.spinner("Loading price assessment specifications..."):
        spec_options = get_pa_specifications(token, page_size=page_size)
    spec_map = {name: _id for _id, name in spec_options}
    spec_names = [name for (_id, name) in spec_options]
except Exception as e:
    st.error(f"Authentication / loading specs failed: {e}")
    st.stop()

st.subheader("Filters")
col1, col2, col3 = st.columns([3,2,2])
with col1:
    selected_spec_names = st.multiselect("Price Assessment Specification (select one or more)", options=spec_names)
    selected_spec_ids = [spec_map[n] for n in selected_spec_names if n in spec_map]
with col2:
    created_after_date = st.date_input("createdAfter date", value=(date.today() - timedelta(days=7)))
    created_after_time = st.time_input("createdAfter time (UTC)", value=time(0,0))
with col3:
    auto_fetch_related = st.checkbox("Auto-fetch related resources for selected event types (e.g., Corrected)", value=True)
    max_related_calls = st.number_input("Max related calls", value=200, min_value=1, step=1)

# Button to format createdAfter and fetch dataEvents
created_after_dt = datetime.combine(created_after_date, created_after_time)
# Format required: 20200720T164700Z
created_after_str = created_after_dt.strftime('%Y%m%dT%H%M%SZ')

if st.button("Fetch dataEvents"):
    if not selected_spec_ids:
        st.warning("Please select at least one price assessment specification to filter on.")
    else:
        with st.spinner("Fetching dataEvents (paginated)..."):
            try:
                events, included = fetch_paginated_dataevents(token, selected_spec_ids, created_after_str, page_size=page_size)
                events_df = events_to_dataframe(events)
                st.session_state['events_df'] = events_df
                st.session_state['events_raw'] = events  # keep raw for debugging if needed
                st.success(f"Fetched {len(events_df)} events")
            except Exception as e:
                st.error(f"Failed to fetch dataEvents: {e}")
                st.session_state['events_df'] = pd.DataFrame()

# Display events table and filters
events_df = st.session_state.get('events_df', pd.DataFrame())

st.subheader("Events")
if events_df.empty:
    st.info("No events loaded. Choose filters and click 'Fetch dataEvents'.")
else:
    # Allow user to filter by eventType values present in the data
    event_types = sorted(events_df['eventType'].dropna().unique())
    chosen_event_types = st.multiselect("Filter eventType", options=event_types, default=event_types)
    filtered_events = events_df[events_df['eventType'].isin(chosen_event_types)].copy()
    st.dataframe(filtered_events)

    # Download button
    st.download_button(
        "Download events CSV",
        filtered_events.to_csv(index=False).encode('utf-8'),
        "icis_dataevents.csv",
        "text/csv"
    )

    # If user selected 'Corrected' (case-insensitive) or any event type and auto fetch enabled => fetch related links
    if auto_fetch_related:
        # Find events in filtered set that have a related_link
        events_with_related = filtered_events[filtered_events['related_link'].notna()]
        st.write(f"Events with related resources: {len(events_with_related)}")
        if not events_with_related.empty:
            if st.button("Fetch related resources for filtered events"):
                # Build list of (event_id, related_link)
                related_list = list(events_with_related[['event_id', 'related_link']].itertuples(index=False, name=None))
                with st.spinner("Fetching related resources..."):
                    related_df = fetch_and_normalize_related(token, related_list, max_calls=int(max_related_calls))
                    st.session_state['related_df'] = related_df
                    st.success(f"Fetched related resources rows: {len(related_df)}")
    else:
        st.info("Auto-fetch related resources is disabled. Toggle it on to enable fetching.")

related_df = st.session_state.get('related_df', pd.DataFrame())
st.subheader("Related Resources (fetched from eventResources.related)")
if related_df.empty:
    st.info("No related resources fetched yet. Select events and click 'Fetch related resources for filtered events'.")
else:
    st.dataframe(related_df)
    st.download_button(
        "Download related resources CSV",
        related_df.to_csv(index=False).encode('utf-8'),
        "icis_related_resources.csv",
        "text/csv"
    )

st.markdown("---")
st.caption(
    "Notes: • createdAfter is formatted as YYYYMMDDTHHMMSSZ and sent as-is to the API. • related links returned by dataEvents are followed and normalized; payloads differ per resource type so the related-resources table uses a flattened attribute scheme (attr_<name>). "
    "• Included objects referenced by data items (e.g., period) are expanded into columns using the relationship name as prefix (e.g., period_startDate, period_absolutePeriodLabel) and also with a canonical 'period_' prefix for period objects."
)