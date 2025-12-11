import streamlit as st
import requests
import pandas as pd
from datetime import datetime, date, timedelta
from typing import List, Dict, Tuple, Any

API_BASE_ENERGY = "https://api.icis.com/energy/v1"

st.set_page_config(layout="wide", page_title="ICIS Indices Dashboard")

def _make_absolute_url(next_link: str, api_base: str = API_BASE_ENERGY) -> str:
    if not next_link:
        return None
    if next_link.startswith('http'):
        return next_link
    if not next_link.startswith('/'):
        next_link = '/' + next_link
    return f"{api_base}{next_link}"

def get_bearer_token(client_id: str, client_secret: str) -> str:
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

def get_pa_specifications(token: str, page_size: int = 1000) -> List[Tuple[str,str]]:
    """
    Load priceAssessment specifications from /priceAssessments/specifications.
    Return list of (id, name).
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
    spec_options = [(item['id'], item['attributes'].get('name', f"id:{item['id']}")) for item in specs]
    return sorted(spec_options, key=lambda x: x[1].lower())

def fetch_paginated_indices(
    token: str,
    spec_ids: List[str],
    created_for_start: str,
    created_for_end: str,
    page_size: int = 1000,
    max_pages: int = 1000
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Call /indices with filters:
      filter[specificationId]=<csv>
      filter[createdForDateStart]=YYYYMMDD
      filter[createdForDateEnd]=YYYYMMDD
    Returns (data_list, included_list)
    """
    headers = {'Authorization': f'Bearer {token}', 'Accept': 'application/json'}
    spec_id_str = ",".join(str(x) for x in spec_ids) if isinstance(spec_ids, (list, tuple)) else str(spec_ids)
    url = (
        f"{API_BASE_ENERGY}/indices"
        f"?filter[specificationId]={spec_id_str}"
        f"&filter[createdForDateStart]={created_for_start}"
        f"&filter[createdForDateEnd]={created_for_end}"
        f"&page[size]={page_size}"
    )
    data_acc = []
    included_acc = []
    pages = 0
    while url and pages < max_pages:
        r = requests.get(url, headers=headers)
        r.raise_for_status()
        payload = r.json()
        data_acc.extend(payload.get('data', []) or [])
        included_acc.extend(payload.get('included', []) or [])
        next_link = payload.get('links', {}).get('next')
        url = _make_absolute_url(next_link) if next_link else None
        pages += 1
    return data_acc, included_acc

def _build_included_lookup(included: List[Dict[str, Any]]) -> Dict[Tuple[str,str], Dict[str,Any]]:
    lookup = {}
    if not included:
        return lookup
    for obj in included:
        t = obj.get('type')
        i = obj.get('id')
        attrs = obj.get('attributes', {}) or {}
        lookup[(t, i)] = attrs
    return lookup

def process_indices(data_items: List[Dict[str,Any]], included: List[Dict[str,Any]]) -> pd.DataFrame:
    """
    Flatten index data items together with included objects (periods etc).
    - Flattens item.attributes -> attr_<name>
    - For relationships that reference included objects (e.g., period), flatten included attributes
      into columns prefixed by the relationship name (e.g., period_startDate) and also period_<name> for convenience.
    """
    rows = []
    included_lookup = _build_included_lookup(included)
    for item in data_items:
        rec = {
            'resource_type': item.get('type'),
            'resource_id': item.get('id')
        }
        attrs = item.get('attributes') or {}
        # flatten attributes
        for k, v in attrs.items():
            rec[f"attr_{k}"] = v
        # relationships: pull included attributes where possible
        rels = item.get('relationships') or {}
        for rel_name, rel_obj in rels.items():
            rel_data = rel_obj.get('data')
            if rel_data is None:
                continue
            if isinstance(rel_data, dict):
                rid = rel_data.get('id')
                rtype = rel_data.get('type')
                included_attrs = included_lookup.get((rtype, rid))
                if included_attrs:
                    # flatten using relationship name as prefix
                    for k, v in included_attrs.items():
                        rec[f"{rel_name}_{k}"] = v
                    # if this is a period, also create canonical period_ prefixed columns
                    if rtype == 'period':
                        for k, v in included_attrs.items():
                            rec[f"period_{k}"] = v
                else:
                    rec[f"{rel_name}_id"] = rid
                    rec[f"{rel_name}_type"] = rtype
            elif isinstance(rel_data, list):
                ids = [x.get('id') for x in rel_data if isinstance(x, dict) and 'id' in x]
                rec[f"{rel_name}_ids"] = ",".join(ids) if ids else None
                # try to attach included attrs for each element index if available
                for idx, x in enumerate(rel_data):
                    rid = x.get('id')
                    rtype = x.get('type')
                    included_attrs = included_lookup.get((rtype, rid))
                    if included_attrs:
                        for k, v in included_attrs.items():
                            rec[f"{rel_name}_{idx}_{k}"] = v
                        if rtype == 'period':
                            for k, v in included_attrs.items():
                                rec[f"period_{idx}_{k}"] = v
        # include raw relationships for diagnostics
        rec['relationships_raw'] = rels
        rows.append(rec)
    if rows:
        df = pd.DataFrame(rows)
        # Try convert common date-like columns to datetime
        for col in df.columns:
            if col.lower().endswith('date') or col.lower().endswith('referencedate'):
                try:
                    df[col] = pd.to_datetime(df[col], errors='ignore')
                except Exception:
                    pass
        return df
    else:
        return pd.DataFrame()

# --- UI ---
with st.sidebar:
    st.title("ICIS Indices Dashboard")
    client_id = st.text_input("Client ID")
    client_secret = st.text_input("Client Secret", type="password")
    page_size = st.slider("API page size", min_value=10, max_value=1000, value=1000)
    st.markdown("---")
    st.write("Choose price-assessment specification(s) and a createdFor date range to fetch indices.")
    st.markdown("createdForDate filters expect YYYYMMDD (date pickers below format accordingly).")

st.header("Indices Explorer")

if not client_id or not client_secret:
    st.info("Enter Client ID and Client Secret in the sidebar to continue.")
    st.stop()

# Authenticate and load price assessment specifications
try:
    with st.spinner("Authenticating..."):
        token = get_bearer_token(client_id, client_secret)
    with st.spinner("Loading price-assessment specifications..."):
        pa_specs = get_pa_specifications(token, page_size=page_size)
    spec_map = {name: _id for _id, name in pa_specs}
    spec_names = [name for (_id, name) in pa_specs]
except Exception as e:
    st.error(f"Failed to authenticate or load specifications: {e}")
    st.stop()

# Filters
col1, col2, col3 = st.columns([3,2,2])
with col1:
    selected_names = st.multiselect("Price Assessment Specification(s)", options=spec_names)
    selected_ids = [spec_map[n] for n in selected_names if n in spec_map]
with col2:
    default_end = date.today()
    default_start = default_end - timedelta(days=7)
    created_for_start = st.date_input("Created For Start (YYYYMMDD)", value=default_start)
    created_for_end = st.date_input("Created For End (YYYYMMDD)", value=default_end)
with col3:
    max_pages = st.number_input("Max pages to fetch", value=100, min_value=1, step=1)

# Format dates to YYYYMMDD
created_for_start_str = created_for_start.strftime("%Y%m%d")
created_for_end_str = created_for_end.strftime("%Y%m%d")

if st.button("Fetch indices"):
    if not selected_ids:
        st.warning("Select at least one price-assessment specification.")
    else:
        with st.spinner("Fetching indices (paginated)..."):
            try:
                data_items, included = fetch_paginated_indices(
                    token, selected_ids, created_for_start_str, created_for_end_str,
                    page_size=page_size, max_pages=int(max_pages)
                )
                indices_df = process_indices(data_items, included)
                st.session_state['indices_df'] = indices_df
                st.session_state['indices_included'] = included
                st.success(f"Fetched {len(data_items)} index items, expanded to {len(indices_df)} rows")
            except Exception as e:
                st.error(f"Failed to fetch indices: {e}")
                st.session_state['indices_df'] = pd.DataFrame()
                st.session_state['indices_included'] = []

indices_df = st.session_state.get('indices_df', pd.DataFrame())

st.subheader("Indices Results")
if indices_df.empty:
    st.info("No indices loaded. Set filters and click 'Fetch indices'.")
else:
    # Basic interactive filter helpers: show a selectbox for resource_type if present
    if 'resource_type' in indices_df.columns:
        types = sorted(indices_df['resource_type'].dropna().unique())
        chosen = st.multiselect("Filter resource_type", options=types, default=types)
        visible_df = indices_df[indices_df['resource_type'].isin(chosen)].copy()
    else:
        visible_df = indices_df.copy()

    # If period_relativePeriodLabel or period_absolutePeriodLabel exist allow filter
    if 'period_relativePeriodLabel' in visible_df.columns:
        rels = sorted(visible_df['period_relativePeriodLabel'].dropna().unique())
        sel_rel = st.multiselect("Filter period.relativePeriodLabel", options=rels, default=rels)
        visible_df = visible_df[visible_df['period_relativePeriodLabel'].isin(sel_rel)]

    st.dataframe(visible_df)

    st.download_button(
        "Download indices CSV",
        visible_df.to_csv(index=False).encode('utf-8'),
        "icis_indices.csv",
        "text/csv"
    )

st.markdown("---")
st.caption(
    "Notes: • This explorer calls /indices and expands included objects (periods etc) into separate columns (period_<field>). "
    "• createdFor date filters are sent in YYYYMMDD format as required by the API. "
    "• If you want richer typed columns (e.g., Midpoint, Bid, Offer), tell me the fields you need and I can map them explicitly."
)