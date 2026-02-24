import os
import csv
from datetime import datetime, timezone
from xmlrpc import client
from dotenv import load_dotenv

from twisted.internet import reactor

# ctrader-open-api package
from ctrader_open_api.client import Client
from ctrader_open_api.messages import OpenApiMessages_pb2 as OAM
stage = "WAIT_APP_AUTH_RES"

def decode_envelope(envelope):
    pt = getattr(envelope, "payloadType", None)
    if pt is None:
        pt = getattr(envelope, "payload_type", None)

    payload = getattr(envelope, "payload", None)

    # Heartbeat / keepalive
    if pt == 51:
        return None

    if payload is None:
        return None

    # 2101 -> ApplicationAuthRes
    if pt == 2101:
        m = OAM.ProtoOAApplicationAuthRes()
        m.ParseFromString(payload)
        return m

    # 2150 -> GetAccountListByAccessTokenRes
    if pt == 2150:
        m = OAM.ProtoOAGetAccountListByAccessTokenRes()
        m.ParseFromString(payload)
        return m

    # 2103 -> AccountAuthRes
    if pt == 2103:
        m = OAM.ProtoOAAccountAuthRes()
        m.ParseFromString(payload)
        return m

    # 2115 -> SymbolsListRes  ✅ final step
    if pt == 2115:
        m = OAM.ProtoOASymbolsListRes()
        m.ParseFromString(payload)
        return m

    return None





    type_map = {
    2101: OAM.ProtoOAApplicationAuthRes,
    51:   OAM.ProtoHeartbeatEvent,  # harmless keepalive; ignore later
    OAM._PROTOOAAPPLICATIONAUTHRES: OAM.ProtoOAApplicationAuthRes,
    OAM._PROTOOAGETACCOUNTLISTBYACCESSTOKENRES: OAM.ProtoOAGetAccountListByAccessTokenRes,
    OAM._PROTOOAACCOUNTAUTHRES: OAM.ProtoOAAccountAuthRes,
    OAM._PROTOOASYMBOLSLISTRES: OAM.ProtoOASymbolsListRes,
}


    msg_cls = type_map.get(pt)
    if msg_cls is None:
        print("RX envelope payloadType:", pt, "(ignored)")
        return None, pt

    msg = msg_cls()
    msg.ParseFromString(payload)
    return msg, pt


load_dotenv()

HOST = os.getenv("CTRADER_HOST", "live.ctraderapi.com")
PORT = int(os.getenv("CTRADER_PORT", "5035"))

CLIENT_ID = os.getenv("CTRADER_CLIENT_ID")
CLIENT_SECRET = os.getenv("CTRADER_CLIENT_SECRET")
ACCESS_TOKEN = os.getenv("CTRADER_ACCESS_TOKEN")

if not CLIENT_ID or not CLIENT_SECRET or not ACCESS_TOKEN:
    raise SystemExit("Missing credentials in .env: CTRADER_CLIENT_ID / CTRADER_CLIENT_SECRET / CTRADER_ACCESS_TOKEN")

OUT_FILE = f"symbols_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"
account_id = None


def write_symbols(symbols):
    with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["symbolId", "symbolName", "description", "enabled", "minVolume", "maxVolume", "stepVolume"])
        for s in symbols:
            w.writerow([
                getattr(s, "symbolId", ""),
                getattr(s, "symbolName", ""),
                getattr(s, "description", ""),
                getattr(s, "enabled", ""),
                getattr(s, "minVolume", ""),
                getattr(s, "maxVolume", ""),
                getattr(s, "stepVolume", ""),
            ])


def on_connected(client):
    global stage
    stage = "WAIT_APP_AUTH_RES"
    print("Connected -> sending app auth")
    client.send(OAM.ProtoOAApplicationAuthReq(clientId=CLIENT_ID, clientSecret=CLIENT_SECRET))


import traceback

def on_message(client, msg):
    global account_id, stage

    try:
        # ---- DEBUG: show envelope payloadType so we know what's arriving ----
        if msg.__class__.__name__ == "ProtoMessage":
            pt = getattr(msg, "payloadType", None)
            if pt is None:
                pt = getattr(msg, "payload_type", None)
            print("ENVELOPE payloadType:", pt, "| stage:", stage)

            decoded = decode_envelope(msg)
            if decoded is None:
                return
            msg = decoded  # replace envelope with decoded inner message

        print("RX:", msg.__class__.__name__)

        t = msg.__class__.__name__

        # ---- Stage 1: App auth response ----
        if t == "ProtoOAApplicationAuthRes":
            print("App auth OK -> requesting accounts")
            stage = "WAIT_ACCOUNT_LIST_RES"
            client.send(OAM.ProtoOAGetAccountListByAccessTokenReq(
                accessToken=ACCESS_TOKEN
            ))
            return

        # ---- Stage 2: Account list response ----
        if t == "ProtoOAGetAccountListByAccessTokenRes":
            if not getattr(msg, "ctidTraderAccount", None):
                print("No accounts returned. Your access token may not be authorized to any account.")
                client.stopService()
                reactor.stop()
                return

            account_id = msg.ctidTraderAccount[0].ctidTraderAccountId
            print("Using account_id:", account_id, "-> account auth")
            stage = "WAIT_ACCOUNT_AUTH_RES"
            client.send(OAM.ProtoOAAccountAuthReq(
                ctidTraderAccountId=account_id,
                accessToken=ACCESS_TOKEN
            ))
            return

        # ---- Stage 3: Account auth response ----
        if t == "ProtoOAAccountAuthRes":
            print("Account auth OK -> requesting symbols")
            stage = "WAIT_SYMBOLS_LIST_RES"
            client.send(OAM.ProtoOASymbolsListReq(
                ctidTraderAccountId=account_id
            ))
            return

        # ---- Stage 4: Symbols list response ----
        if t == "ProtoOASymbolsListRes":
            print("Received symbols:", len(msg.symbol))
            write_symbols(msg.symbol)
            print("Saved:", OUT_FILE)

            client.stopService()
            reactor.stop()
            return

        # ---- Anything else (ignored but visible) ----
        print("RX (ignored message type):", t)

    except Exception:
        print("ERROR in on_message:")
        traceback.print_exc()
        try:
            client.stopService()
        except Exception:
            pass
        try:
            reactor.stop()
        except Exception:
            pass




def main():
    # IMPORTANT: for this library version, the protocol is the TcpProtocol CLASS, not a string
    from ctrader_open_api.tcpProtocol import TcpProtocol
    client = Client(HOST, PORT, TcpProtocol)

    client.setConnectedCallback(lambda *args: on_connected(client))
    client.setMessageReceivedCallback(lambda *args: on_message(client, args[-1]))  # <-- key fix
    client.setDisconnectedCallback(lambda *args: print("Disconnected", args))



    print(f"Connecting to {HOST}:{PORT} ...")
    client.startService()
    reactor.run()


if __name__ == "__main__":
    main()
