from datetime import datetime, timezone
from twisted.internet import reactor
from ctrader_open_api.client import Client
from ctrader_open_api.messages import OpenApiMessages_pb2 as OAM
from ctrader_open_api.tcpProtocol import TcpProtocol
from dotenv import load_dotenv
import os

load_dotenv()

CLIENT_ID = os.getenv("CTRADER_CLIENT_ID")
CLIENT_SECRET = os.getenv("CTRADER_CLIENT_SECRET")
ACCESS_TOKEN = os.getenv("CTRADER_ACCESS_TOKEN")

def connect_and_auth(host: str, port: int, account_id: int, on_ready):
    """
    Robust handshake for your specific server behavior:
    - pt=2101 arrives with empty payload as an ACK -> proceed anyway
    - ignore pt=51 heartbeats
    - decode payload-bearing messages stage-by-stage
    - watchdog timeout if nothing progresses
    """

    if not CLIENT_ID or not CLIENT_SECRET or not ACCESS_TOKEN:
        raise SystemExit("Missing CTRADER_CLIENT_ID / CTRADER_CLIENT_SECRET / CTRADER_ACCESS_TOKEN in .env")

    client = Client(host, port, TcpProtocol)
    stage = {"name": "WAIT_APP_AUTH_RES"}
    last_progress = {"ts": datetime.now(timezone.utc)}

    def mark_progress(label: str):
        last_progress["ts"] = datetime.now(timezone.utc)
        print(label)

    def env_payload_type(envelope):
        pt = getattr(envelope, "payloadType", None)
        if pt is None:
            pt = getattr(envelope, "payload_type", None)
        try:
            return int(pt)
        except Exception:
            return pt

    def env_payload_bytes(envelope):
        payload = getattr(envelope, "payload", None)
        if payload is None:
            return None
        if isinstance(payload, (bytes, bytearray)) and len(payload) == 0:
            return None
        return payload

    def try_parse(payload, cls):
        m = cls()
        try:
            m.ParseFromString(payload)
            return m
        except Exception:
            return None
        
    def watchdog():
        age = (datetime.now(timezone.utc) - last_progress["ts"]).total_seconds()
        if age > 25:
            print(f"[TIMEOUT] No progress for {int(age)}s at stage={stage['name']}.")
            try:
                client.stopService()
            except Exception:
                pass
            try:
                reactor.stop()
            except Exception:
                pass
            return
        reactor.callLater(5, watchdog)

    def on_connected(_ignored=None):
        stage["name"] = "WAIT_APP_AUTH_RES"
        mark_progress(f"Connected -> sending app auth to {host}:{port}")
        client.send(OAM.ProtoOAApplicationAuthReq(clientId=CLIENT_ID, clientSecret=CLIENT_SECRET))
        reactor.callLater(5, watchdog)

    def on_message(envelope):
        if envelope.__class__.__name__ != "ProtoMessage":
            return

        pt = env_payload_type(envelope)
        raw_payload = getattr(envelope, "payload", b"")
        plen = len(raw_payload) if isinstance(raw_payload, (bytes, bytearray)) else 0

        print(f"ENVELOPE pt={pt} payload_len={plen} stage={stage['name']}")

        # heartbeat
        if pt == 51:
            return

        st = stage["name"]

        # ---- CRITICAL: your server sends pt=2101 with empty payload as ACK ----
        if st == "WAIT_APP_AUTH_RES" and pt == 2101 and plen == 0:
            mark_progress("RX: (ack) AppAuth -> requesting accounts")
            stage["name"] = "WAIT_ACCOUNT_LIST_RES"
            client.send(OAM.ProtoOAGetAccountListByAccessTokenReq(accessToken=ACCESS_TOKEN))
            return

        payload = env_payload_bytes(envelope)
        if not payload:
            return

        if st == "WAIT_APP_AUTH_RES":
            decoded = try_parse(payload, OAM.ProtoOAApplicationAuthRes)
            if decoded:
                mark_progress("RX: ProtoOAApplicationAuthRes -> requesting accounts")
                stage["name"] = "WAIT_ACCOUNT_LIST_RES"
                client.send(OAM.ProtoOAGetAccountListByAccessTokenReq(accessToken=ACCESS_TOKEN))
            return

        if st == "WAIT_ACCOUNT_LIST_RES":
            decoded = try_parse(payload, OAM.ProtoOAGetAccountListByAccessTokenRes)
            if decoded:
                mark_progress("RX: ProtoOAGetAccountListByAccessTokenRes -> account auth")
                stage["name"] = "WAIT_ACCOUNT_AUTH_RES"
                client.send(OAM.ProtoOAAccountAuthReq(ctidTraderAccountId=account_id, accessToken=ACCESS_TOKEN))
            return

        if st == "WAIT_ACCOUNT_AUTH_RES":
            decoded = try_parse(payload, OAM.ProtoOAAccountAuthRes)
            if decoded:
                mark_progress("RX: ProtoOAAccountAuthRes -> requesting symbols list")
                stage["name"] = "WAIT_SYMBOLS_LIST"
                client.send(OAM.ProtoOASymbolsListReq(ctidTraderAccountId=account_id))
            return

        if st == "WAIT_SYMBOLS_LIST":

        # Try decoding as SymbolsListRes
            try:
                decoded = OAM.ProtoOASymbolsListRes()
                decoded.ParseFromString(payload)

        # If it has symbols, it's valid
                if hasattr(decoded, "symbol") and len(decoded.symbol) >= 0:
                    mark_progress("RX: Symbols list -> ready")
                    on_ready(client, decoded)
                    return

            except Exception:
                pass

            return
    
    client.setConnectedCallback(lambda *args: on_connected(args[0] if args else None))
    client.setMessageReceivedCallback(lambda *args: on_message(args[-1]))
    client.setDisconnectedCallback(lambda *args: print("Disconnected", args))

    print(f"Connecting to {host}:{port} ...")
    client.startService()