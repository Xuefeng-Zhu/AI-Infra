"""API-key auth.

For the demo, accept any Authorization: Bearer <key> that matches the
INFERSERV_API_KEY env var. Real prod would use a key registry with
scoped permissions and key rotation.
"""
import os

API_KEY = os.getenv("INFERSERV_API_KEY", "dev-key")


def check_api_key(auth_header):
    """Return True iff Authorization is 'Bearer <API_KEY>'."""
    if not auth_header:
        return False
    parts = auth_header.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    return parts[1] == API_KEY