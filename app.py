

import streamlit as st
from datetime import datetime
from blog_fetcher import fetch_blogs, BLOG_SOURCES

st.set_page_config(page_title="AI Blogs Tracker", page_icon="📡", layout="wide")

TIMEFRAME_OPTIONS = {
    "Last 1 day (24h)": 1,
    "Last 2 days": 2,
    "Last 3 days": 3,
    "Last 7 days (1 week)": 7,
    "Last 14 days (2 weeks)": 14,
    "Last 30 days (1 month)": 30,
    "Last 60 days (2 months)": 60,
    "Custom": None,
}

if "blogs" not in st.session_state:
    st.session_state.blogs = []
if "last_updated" not in st.session_state:
    st.session_state.last_updated = None
if "last_days" not in st.session_state:
    st.session_state.last_days = None

# ── Sidebar ──
with st.sidebar:
    st.header("Sources")
    all_names = sorted(BLOG_SOURCES.keys())
    selected = st.multiselect("Companies to include:", all_names, default=all_names)

    st.divider()
    st.subheader("Timeframe")
    timeframe_label = st.selectbox("Fetch posts from:", list(TIMEFRAME_OPTIONS.keys()), index=0)
    preset_days = TIMEFRAME_OPTIONS[timeframe_label]
    if preset_days is None:
        days_back = int(st.number_input("Days back:", min_value=1, max_value=365, value=5, step=1))
    else:
        days_back = preset_days

    include_undated = st.checkbox(
        "Include posts without visible dates",
        value=False,
        help="Some blog listing pages don't show publish dates on cards.",
    )

    st.divider()
    st.subheader("Add custom source")
    new_name = st.text_input("Company name:", placeholder="e.g. xAI")
    new_url = st.text_input("Blog page URL:", placeholder="e.g. https://x.ai/blog")

    st.divider()
    st.caption(f"{len(selected)} source(s) selected")

# ── Main ──
st.title("AI Blogs Tracker")
st.caption("Latest technical blogs from top AI companies & research labs")

col1, col2 = st.columns([3, 1])
with col2:
    fetch_clicked = st.button("🔄 Fetch Latest", use_container_width=True)
with col1:
    if st.session_state.last_updated:
        tf_note = f" (last {st.session_state.last_days} day(s))" if st.session_state.last_days else ""
        st.info(f"Last updated: {st.session_state.last_updated.strftime('%B %d, %Y at %I:%M %p')}{tf_note}")
    else:
        st.warning("Click **Fetch Latest** to load blogs.")

if fetch_clicked:
    extra = {}
    if new_name.strip() and new_url.strip():
        extra[new_name.strip()] = new_url.strip()

    if not selected and not extra:
        st.error("Select at least one company or add a custom source.")
    else:
        active_sources = {k: BLOG_SOURCES[k] for k in selected}
        progress_bar = st.progress(0.0, text=f"Starting fetch for {len(active_sources) + len(extra)} source(s)...")

        def _update_progress(message: str, fraction: float) -> None:
            progress_bar.progress(min(max(fraction, 0.0), 1.0), text=message)

        try:
            st.session_state.blogs = fetch_blogs(
                extra_sources=extra or None,
                selected_sources=active_sources,
                on_progress=_update_progress,
                include_undated=include_undated,
                days=days_back,
            )
            st.session_state.last_updated = datetime.now()
            st.session_state.last_days = days_back
        except Exception as e:
            progress_bar.empty()
            st.error(f"Failed to fetch blogs: {e}")
            st.stop()
        st.rerun()

st.divider()

if st.session_state.blogs:
    source_list = sorted(set(b.get("source", "Unknown") for b in st.session_state.blogs))
    filter_sources = st.multiselect("Filter by source:", source_list, default=source_list)

    filtered = [b for b in st.session_state.blogs if b.get("source") in filter_sources]
    tf_days = st.session_state.last_days or 1
    st.markdown(f"**{len(filtered)} blog(s)** from {len(source_list)} source(s) in the last {tf_days} day(s)")
    if len(source_list) < len(selected):
        st.caption("Sources without posts in this timeframe are hidden. Increase **Timeframe** in the sidebar to see older posts.")

    for blog in filtered:
        with st.container():
            c1, c2 = st.columns([4, 1])
            with c1:
                title = blog.get("title", "Untitled")
                url = blog.get("url", "#")
                st.markdown(f"### [{title}]({url})")
            with c2:
                st.caption(f"🏢 {blog.get('source', 'Unknown')}")
                pub = blog.get("published_date", "Recent")
                st.caption(f"📅 {pub}")
            st.divider()
elif st.session_state.last_updated:
    tf_days = st.session_state.last_days or 1
    st.info(f"No blogs found in the last {tf_days} day(s). Try increasing **Timeframe** in the sidebar.")
