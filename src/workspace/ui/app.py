"""Streamlit frontend with GCP Secret Manager login, model status badge, and deployed Cloud Run Agent integration."""

import hmac
import os
from typing import Any
from urllib.parse import urlsplit

from google.cloud import secretmanager
import google.auth.transport.requests
from google.oauth2 import id_token
import requests
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO_IMAGE = os.path.join(BASE_DIR, "images", "avatar.jpeg")
AVATAR_IMAGE = os.path.join(BASE_DIR, "images", "avatar.jpeg")

st.set_page_config(page_title="Medicare Outreach AI PoC", page_icon=AVATAR_IMAGE)


@st.cache_resource
def load_auth_credentials() -> tuple[str, str]:
    """Load login credentials injected from or fetched directly via GCP Secret Manager."""
    env_user = os.getenv("APP_USERNAME")
    env_pass = os.getenv("APP_PASSWORD")
    if env_user and env_pass:
        return env_user.strip(), env_pass.strip()

    project_id = os.getenv("GOOGLE_CLOUD_PROJECT", "")
    user_secret_id = os.getenv("USERNAME_SECRET_ID", "streamlit-auth-username")
    pass_secret_id = os.getenv("PASSWORD_SECRET_ID", "streamlit-auth-password")

    client = secretmanager.SecretManagerServiceClient()
    user_name = f"projects/{project_id}/secrets/{user_secret_id}/versions/latest"
    pass_name = f"projects/{project_id}/secrets/{pass_secret_id}/versions/latest"

    username = client.access_secret_version(request={"name": user_name}).payload.data.decode("utf-8").strip()
    password = client.access_secret_version(request={"name": pass_name}).payload.data.decode("utf-8").strip()
    return username, password


def _agent_base_url() -> str:
    return os.getenv("AGENT_SERVICE_URL", "http://127.0.0.1:8082").rstrip("/")


def _agent_auth_headers(target_url: str) -> dict[str, str]:
    """Attach a Google-signed OIDC ID token when calling an HTTPS Cloud Run Agent service."""
    headers = {"Content-Type": "application/json"}
    parsed = urlsplit(target_url)
    if parsed.scheme != "https":
        return headers

    audience = f"{parsed.scheme}://{parsed.netloc}"
    env_token = os.getenv("AGENT_SERVICE_ID_TOKEN")
    if env_token:
        headers["Authorization"] = f"Bearer {env_token}"
        return headers

    auth_req = google.auth.transport.requests.Request()
    token = id_token.fetch_id_token(auth_req, audience)
    headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_agent_status() -> dict[str, Any] | None:
    """Fetch active custom model metadata from the deployed Agent service."""
    health_url = f"{_agent_base_url()}/health"
    try:
        resp = requests.get(health_url, headers=_agent_auth_headers(health_url), timeout=10)
        if resp.ok:
            return resp.json().get("custom_model")
    except Exception:
        return None
    return None


def call_deployed_agent(prompt: str, history: list[dict[str, str]]) -> str:
    """Send user prompt and conversation history to the deployed Cloud Run Agent service."""
    chat_url = f"{_agent_base_url()}/chat"
    resp = requests.post(
        chat_url,
        json={"prompt": prompt, "history": history},
        headers=_agent_auth_headers(chat_url),
        timeout=120,
    )
    resp.raise_for_status()
    return str(resp.json()["response"])


def require_login() -> None:
    """Gate the public application behind credentials stored in GCP Secret Manager."""
    if st.session_state.get("authenticated", False):
        return

    st.image(LOGO_IMAGE, width="stretch")
    st.subheader("Sign In Required")

    try:
        expected_user, expected_pass = load_auth_credentials()
    except Exception as err:
        st.error(f"Unable to load credentials from GCP Secret Manager: {err}")
        st.stop()

    with st.form("login_form", clear_on_submit=False):
        username_input = st.text_input("Username")
        password_input = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign In", use_container_width=True)

    if submitted:
        user_ok = hmac.compare_digest(username_input.strip(), expected_user)
        pass_ok = hmac.compare_digest(password_input, expected_pass)
        if user_ok and pass_ok:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Invalid username or password.")

    st.stop()


require_login()

if "messages" not in st.session_state:
    st.session_state.messages = []

prompt = st.chat_input("Welcome!")

with st.sidebar:
    st.markdown("### Active ML Model")
    model_info = fetch_agent_status()
    if model_info and model_info.get("status") == "healthy":
        st.caption(f"**Version:** `{model_info.get('model_version')}`")
        st.caption(f"**Trained:** `{model_info.get('training_years')}` (`{model_info.get('training_rows')}` rows)")
        st.caption(f"**Predicts Year:** `{model_info.get('target_prediction_year')}`")
    else:
        st.caption("Model status unavailable")

    if st.button("Refresh Model Status", use_container_width=True):
        st.rerun()
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if st.button("Sign Out", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.messages = []
        st.rerun()

# Home page logo, shown when the application opens until the conversation starts
if not st.session_state.messages and not prompt:
    st.image(LOGO_IMAGE, width="stretch")

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    avatar = AVATAR_IMAGE if message["role"] == "assistant" else None
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if prompt:
    prior_history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=AVATAR_IMAGE):
        with st.spinner("..."):
            try:
                response = call_deployed_agent(prompt, prior_history)
            except Exception as error:
                response = f"Sorry, something went wrong: {error}"
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
