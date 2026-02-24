import os
from dotenv import load_dotenv

load_dotenv()

print("Client ID:", os.getenv("CTRADER_CLIENT_ID"))
print("Secret:", os.getenv("CTRADER_CLIENT_SECRET"))
print("Token:", os.getenv("CTRADER_ACCESS_TOKEN"))
