"""Make Hugging Face downloads work on machines whose network presents a CA that certifi lacks."""


def use_system_certs():
    """Point Python's SSL at the OS certificate store. Verification stays ON.

    Without this, `requests` (used by huggingface_hub) can fail with
    CERTIFICATE_VERIFY_FAILED on networks that re-sign TLS with a locally trusted CA.
    """
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
