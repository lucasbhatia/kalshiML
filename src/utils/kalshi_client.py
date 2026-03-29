"""Kalshi API client with rate limiting and RSA-PSS authentication.

Handles both public (no auth) and authenticated endpoints.
Uses cursor-based pagination for list endpoints.
"""

import base64
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import requests
import yaml
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from src.utils.logger import get_logger

logger = get_logger("kalshi.client")


class RateLimiter:
    """Simple token-bucket rate limiter."""

    def __init__(self, max_per_second: int):
        self.min_interval = 1.0 / max_per_second
        self.last_call = 0.0

    def wait(self):
        now = time.monotonic()
        elapsed = now - self.last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_call = time.monotonic()


class KalshiClient:
    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = str(Path(__file__).parent.parent.parent / "config" / "settings.yaml")
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        api_cfg = self.config["api"]
        self.base_url = api_cfg["demo_url"] if api_cfg["use_demo"] else api_cfg["base_url"]
        self.read_limiter = RateLimiter(api_cfg["rate_limit_read"])
        self.write_limiter = RateLimiter(api_cfg["rate_limit_write"])

        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Accept": "application/json",
        })

        # Auth credentials (loaded lazily)
        self._api_key_id: Optional[str] = None
        self._private_key = None

    def _load_auth(self):
        """Load API key and private key from environment."""
        if self._api_key_id is not None:
            return

        from dotenv import load_dotenv
        env_path = Path(__file__).parent.parent.parent / "config" / ".env"
        if env_path.exists():
            load_dotenv(env_path)

        self._api_key_id = os.environ.get("KALSHI_API_KEY_ID")
        pk_path = os.environ.get("KALSHI_PRIVATE_KEY_PATH")

        if pk_path and os.path.exists(pk_path):
            with open(pk_path, "rb") as f:
                self._private_key = serialization.load_pem_private_key(f.read(), password=None)

    def _sign_request(self, method: str, path: str, timestamp_ms: int) -> str:
        """Sign a request using RSA-PSS."""
        self._load_auth()
        if self._private_key is None:
            raise ValueError("Private key not loaded. Set KALSHI_PRIVATE_KEY_PATH in .env")

        message = f"{timestamp_ms}{method}{path}".encode()
        signature = self._private_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.DIGEST_LENGTH,
            ),
            hashes.SHA256(),
        )
        return base64.b64encode(signature).decode()

    def _auth_headers(self, method: str, path: str) -> dict:
        """Generate authentication headers."""
        self._load_auth()
        if not self._api_key_id:
            return {}

        ts_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        signature = self._sign_request(method, path, ts_ms)
        return {
            "KALSHI-ACCESS-KEY": self._api_key_id,
            "KALSHI-ACCESS-SIGNATURE": signature,
            "KALSHI-ACCESS-TIMESTAMP": str(ts_ms),
        }

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[dict] = None,
        json_data: Optional[dict] = None,
        authenticated: bool = False,
    ) -> dict:
        url = f"{self.base_url}{path}"

        if method.upper() == "GET":
            self.read_limiter.wait()
        else:
            self.write_limiter.wait()

        headers = {}
        if authenticated:
            # Sign with the full path including /trade-api/v2 prefix
            sign_path = f"/trade-api/v2{path}"
            headers = self._auth_headers(method.upper(), sign_path)

        max_retries = 5
        for attempt in range(max_retries):
            try:
                resp = self.session.request(
                    method=method,
                    url=url,
                    params=params,
                    json=json_data,
                    headers=headers,
                    timeout=30,
                )
                if resp.status_code == 429:
                    wait = min(2 ** (attempt + 1), 30)
                    logger.warning(f"Rate limited on {method} {path}, waiting {wait}s (attempt {attempt+1})")
                    time.sleep(wait)
                    # Slow down future requests after a 429
                    self.read_limiter.min_interval = max(self.read_limiter.min_interval, 0.5)
                    continue
                resp.raise_for_status()
                return resp.json() if resp.content else {}
            except requests.exceptions.HTTPError as e:
                logger.error(f"HTTP error {resp.status_code} for {method} {path}: {resp.text}")
                raise
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                logger.error(f"Request failed for {method} {path}: {e}")
                raise
        raise requests.exceptions.HTTPError(f"Max retries exceeded for {method} {path}")

    # ── Public endpoints ──

    def get_markets(
        self,
        status: Optional[str] = None,
        series_ticker: Optional[str] = None,
        category: Optional[str] = None,
        cursor: Optional[str] = None,
        limit: int = 200,
    ) -> dict:
        params = {"limit": limit}
        if status:
            params["status"] = status
        if series_ticker:
            params["series_ticker"] = series_ticker
        if category:
            params["category"] = category
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", "/markets", params=params)

    def get_market(self, ticker: str) -> dict:
        return self._request("GET", f"/markets/{ticker}")

    def get_orderbook(self, ticker: str) -> dict:
        return self._request("GET", f"/markets/{ticker}/orderbook")

    def get_trades(
        self,
        ticker: Optional[str] = None,
        cursor: Optional[str] = None,
        limit: int = 200,
    ) -> dict:
        params = {"limit": limit}
        if ticker:
            params["ticker"] = ticker
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", "/markets/trades", params=params)

    def get_candlesticks(
        self,
        ticker: str,
        series_ticker: str,
        period_interval: int = 60,
        cursor: Optional[str] = None,
        limit: int = 1000,
    ) -> dict:
        params = {
            "series_ticker": series_ticker,
            "period_interval": period_interval,
            "limit": limit,
        }
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", f"/markets/{ticker}/candlesticks", params=params)

    def get_series(self, series_ticker: str) -> dict:
        return self._request("GET", f"/series/{series_ticker}")

    def get_event(self, event_ticker: str) -> dict:
        return self._request("GET", f"/events/{event_ticker}")

    # ── Historical endpoints ──

    def get_historical_cutoff(self) -> dict:
        return self._request("GET", "/historical/cutoff")

    def get_historical_markets(
        self,
        cursor: Optional[str] = None,
        limit: int = 200,
    ) -> dict:
        params = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", "/historical/markets", params=params)

    def get_historical_trades(
        self,
        cursor: Optional[str] = None,
        limit: int = 200,
        ticker: Optional[str] = None,
    ) -> dict:
        params = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        if ticker:
            params["ticker"] = ticker
        return self._request("GET", "/historical/trades", params=params)

    def get_historical_candlesticks(
        self,
        ticker: str,
        series_ticker: str,
        period_interval: int = 60,
        cursor: Optional[str] = None,
        limit: int = 1000,
    ) -> dict:
        params = {
            "series_ticker": series_ticker,
            "period_interval": period_interval,
            "limit": limit,
        }
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", f"/historical/markets/{ticker}/candlesticks", params=params)

    # ── Authenticated endpoints ──

    def get_balance(self) -> dict:
        return self._request("GET", "/portfolio/balance", authenticated=True)

    def get_positions(self, cursor: Optional[str] = None, limit: int = 200) -> dict:
        params = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", "/portfolio/positions", params=params, authenticated=True)

    def get_orders(self, cursor: Optional[str] = None, limit: int = 200) -> dict:
        params = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", "/portfolio/orders", params=params, authenticated=True)

    def get_fills(self, cursor: Optional[str] = None, limit: int = 200) -> dict:
        params = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", "/portfolio/fills", params=params, authenticated=True)

    def get_settlements(self, cursor: Optional[str] = None, limit: int = 200) -> dict:
        params = {"limit": limit}
        if cursor:
            params["cursor"] = cursor
        return self._request("GET", "/portfolio/settlements", params=params, authenticated=True)

    def create_order(
        self,
        ticker: str,
        side: str,
        action: str,
        order_type: str,
        yes_price: Optional[int] = None,
        no_price: Optional[int] = None,
        count: int = 1,
    ) -> dict:
        data = {
            "ticker": ticker,
            "side": side,
            "action": action,
            "type": order_type,
            "count": count,
        }
        if yes_price is not None:
            data["yes_price"] = yes_price
        if no_price is not None:
            data["no_price"] = no_price
        return self._request("POST", "/portfolio/orders", json_data=data, authenticated=True)

    def cancel_order(self, order_id: str) -> dict:
        return self._request("DELETE", f"/portfolio/orders/{order_id}", authenticated=True)

    def cancel_all_orders(self) -> dict:
        """Cancel all open orders (batch cancel)."""
        return self._request("DELETE", "/portfolio/orders/batched", authenticated=True)

    # ── Pagination helper ──

    def paginate(self, method, **kwargs) -> list:
        """Auto-paginate through cursor-based results."""
        all_items = []
        cursor = None
        # Determine the result key from the method name
        method_name = method.__name__
        result_keys = {
            "get_markets": "markets",
            "get_historical_markets": "markets",
            "get_historical_trades": "trades",
            "get_trades": "trades",
            "get_candlesticks": "candlesticks",
            "get_historical_candlesticks": "candlesticks",
            "get_positions": "market_positions",
            "get_orders": "orders",
            "get_fills": "fills",
            "get_settlements": "settlements",
        }
        key = result_keys.get(method_name, "items")

        while True:
            result = method(cursor=cursor, **kwargs)
            items = result.get(key, [])
            if not items:
                break
            all_items.extend(items)
            cursor = result.get("cursor")
            if not cursor:
                break
            logger.info(f"Paginating {method_name}: {len(all_items)} items so far")

        return all_items
