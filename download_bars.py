from datetime import datetime, timedelta, timezone
from twisted.internet import reactor
from ctrader_open_api.messages import OpenApiMessages_pb2 as OAM
from ct_client import connect_and_auth
import os


HOST = "live.ctraderapi.com"
PORT = 5035
ACCOUNT_ID = int(os.getenv("CTRADER_ACCOUNT_ID"))

LOOKBACK_DAYS = 30
CHUNK_DAYS = 5
TIMEFRAME_MINUTES = 1


def now_utc():
    return datetime.now(timezone.utc)


def dt_to_ms(dt):
    return int(dt.timestamp() * 1000)


class Downloader:

    def __init__(self, client, symbols_res):
        self.client = client
        self.symbols = symbols_res.symbol
        self.index = 0
        self.period = TIMEFRAME_MINUTES

        self.from_dt = now_utc() - timedelta(days=LOOKBACK_DAYS)
        self.to_dt = now_utc()

        print(f"\nDownloader: {len(self.symbols)} symbols\n")

        # IMPORTANT: override message callback AFTER auth
        self.client.setMessageReceivedCallback(
            lambda *args: self.on_message(args[-1])
        )

        reactor.callLater(0.2, self.next_symbol)

    def next_symbol(self):
        if self.index >= len(self.symbols):
            print("Finished all symbols.")
            reactor.stop()
            return

        self.current_symbol = self.symbols[self.index]
        self.index += 1

        print(
            f"\nDownloading {self.current_symbol.symbolName} "
            f"(symbolId={self.current_symbol.symbolId}) "
            f"M{self.period}..."
        )

        self.window_end = self.to_dt
        reactor.callLater(0.1, self.request_chunk)

    def request_chunk(self):
        if self.window_end <= self.from_dt:
            self.next_symbol()
            return

        window_start = max(
            self.from_dt,
            self.window_end - timedelta(days=CHUNK_DAYS)
        )

        req = OAM.ProtoOAGetTrendbarsReq(
            accountId=ACCOUNT_ID,
            symbolId=self.current_symbol.symbolId,
            period=self.period,  # minutes directly (your SDK style)
            fromTimestamp=dt_to_ms(window_start),
            toTimestamp=dt_to_ms(self.window_end),
            count=5000
        )

        self.client.send(req)

        self.window_end = window_start - timedelta(minutes=self.period)

    def on_message(self, envelope):
        pt = getattr(envelope, "payloadType", None)
        payload = getattr(envelope, "payload", None)

        if not payload:
            return

        # Try parse as trendbars response
        res = OAM.ProtoOAGetTrendbarsRes()
        try:
            res.ParseFromString(payload)
        except Exception:
            return

        bars = getattr(res, "trendbar", [])

        print(f"Received {len(bars)} bars")

        reactor.callLater(0.05, self.request_chunk)


def on_ready(client, symbols_res):
    Downloader(client, symbols_res)


if __name__ == "__main__":
    connect_and_auth(
        host=HOST,
        port=PORT,
        account_id=ACCOUNT_ID,
        on_ready=on_ready
    )
    reactor.run()