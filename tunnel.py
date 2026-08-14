"""
DataPulse AI – Public URL Tunnel via ngrok
Run this script to expose localhost:8888 to the internet.
"""
from pyngrok import ngrok, conf
import time

# You need a free ngrok account token from https://ngrok.com/signup
# Replace YOUR_TOKEN_HERE with your actual token, then run this script
NGROK_TOKEN = "YOUR_TOKEN_HERE"

def start_tunnel():
    conf.get_default().auth_token = NGROK_TOKEN
    
    print("🚀 Starting public URL tunnel for DataPulse AI...")
    public_url = ngrok.connect(8888, "http")
    
    print("\n" + "="*60)
    print(f"  ✅ DataPulse AI is now PUBLIC!")
    print(f"  🌐 Public URL: {public_url}")
    print("="*60)
    print("\n  Share this URL with anyone in the world!")
    print("  Press Ctrl+C to stop the tunnel.\n")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n⛔ Tunnel stopped.")
        ngrok.kill()

if __name__ == "__main__":
    start_tunnel()
