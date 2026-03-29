#!/usr/bin/env python3
"""Generate RSA-2048 PKCS#8 key pair for Kalshi API authentication.

Usage:
    python scripts/generate_keys.py

Generates:
    config/kalshi_private_key.pem
    config/kalshi_public_key.pem

Upload the public key to Kalshi to receive your API key ID.
"""

import os
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa


def generate_keys():
    config_dir = Path(__file__).parent.parent / "config"

    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )

    # Save private key (PKCS#8 format)
    private_path = config_dir / "kalshi_private_key.pem"
    with open(private_path, "wb") as f:
        f.write(
            private_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
    os.chmod(private_path, 0o600)

    # Save public key
    public_path = config_dir / "kalshi_public_key.pem"
    with open(public_path, "wb") as f:
        f.write(
            private_key.public_key().public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        )

    print(f"Private key saved to: {private_path}")
    print(f"Public key saved to:  {public_path}")
    print("\nNext steps:")
    print("1. Upload the PUBLIC key to Kalshi (Settings > API Keys)")
    print("2. Copy the API Key ID you receive")
    print("3. Create config/.env with:")
    print(f"   KALSHI_API_KEY_ID=<your_api_key_id>")
    print(f"   KALSHI_PRIVATE_KEY_PATH={private_path}")


if __name__ == "__main__":
    generate_keys()
