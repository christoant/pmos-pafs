import streamlit as st

if st.query_params.get("healthcheck") == "1":
    st.set_page_config(page_title="PAFS Health Check")

    st.title("PMOS-PAFS Health Check")
    st.success("Streamlit Python rendering is working!")

    st.write("This page does not load any trained models.")

    if st.button("Test rerun"):
        st.success("Button interaction is working!")

else:
    from app import streamlit_app
