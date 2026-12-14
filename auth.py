import os
import hmac
import streamlit as st
from dotenv import load_dotenv

load_dotenv()


def require_login():

    password = os.getenv("DEMO_PASSWORD")

    if not password:
        st.error("Demo password is not configured.")
        st.stop()

    if st.session_state.get("authenticated", False):
        return

    st.title("AI Tech Consultant")

    with st.form("login_form"):

        entered = st.text_input(
            "Access password",
            type="password"
        )

        submitted = st.form_submit_button("Login")

    if submitted:

        if hmac.compare_digest(
            entered.encode("utf-8"),
            password.encode("utf-8")
        ):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")

    st.stop()