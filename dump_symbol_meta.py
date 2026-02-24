import yaml
from twisted.internet import reactor
from ctrader_open_api.messages import OpenApiMessages_pb2 as OAM
from ct_client import connect_and_auth

with open("config.yaml", "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

HOST = CFG["broker"]["host"]
PORT = int(CFG["broker"]["port"])
ACCOUNT_ID = int(CFG["account"]["account_id"])

def on_ready(client, symbols_res):
    wanted = {k: int(v["symbolId"]) for k, v in CFG["symbols"].items()}

    # Build dict from symbols_res
    sym_by_id = {int(s.symbolId): s for s in symbols_res.symbol}

    for name, sid in wanted.items():
        s = sym_by_id.get(sid)
        if not s:
            print(name, sid, "NOT FOUND")
            continue

        digits = getattr(s, "digits", None)
        pip_pos = getattr(s, "pipPosition", None)
        lot = getattr(s, "lotSize", None)
        print(f"{name} id={sid} digits={digits} pipPosition={pip_pos} lotSize={lot}")

    client.stopService()
    reactor.stop()

connect_and_auth(HOST, PORT, ACCOUNT_ID, on_ready)
reactor.run()