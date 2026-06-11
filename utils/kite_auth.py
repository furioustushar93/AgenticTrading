"""
Zerodha Kite Connect Authentication Helper

Run this script daily to generate a new access token.
The access token expires at 6 AM IST every day.

Usage:
    python utils/kite_auth.py
"""

import os
import sys
import webbrowser
from flask import Flask, request
from kiteconnect import KiteConnect

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.kite_config import kite_config

app = Flask(__name__)
kite = None
access_token = None


def get_login_url():
    """Get the Kite login URL"""
    global kite
    kite = KiteConnect(api_key=kite_config.api_key)
    login_url = kite.login_url()
    return login_url


@app.route('/callback')
def callback():
    """Handle OAuth callback from Kite"""
    global access_token
    
    request_token = request.args.get('request_token')
    
    if not request_token:
        return "Error: No request token received", 400
    
    try:
        data = kite.generate_session(
            request_token=request_token,
            api_secret=kite_config.api_secret
        )
        access_token = data['access_token']
        
        # Save to environment file
        env_file = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            '.env'
        )
        
        # Read existing env vars
        env_vars = {}
        if os.path.exists(env_file):
            with open(env_file, 'r') as f:
                for line in f:
                    if '=' in line:
                        key, value = line.strip().split('=', 1)
                        env_vars[key] = value
        
        # Update access token
        env_vars['KITE_ACCESS_TOKEN'] = access_token
        
        # Write back
        with open(env_file, 'w') as f:
            for key, value in env_vars.items():
                f.write(f"{key}={value}\n")
        
        html = f"""
        <html>
        <head><title>Kite Auth Success</title></head>
        <body style="font-family: Arial; padding: 40px; text-align: center;">
            <h1 style="color: green;">✓ Authentication Successful!</h1>
            <p>Access Token has been saved to .env file</p>
            <pre style="background: #f0f0f0; padding: 20px; border-radius: 10px;">
KITE_ACCESS_TOKEN={access_token[:20]}...
            </pre>
            <p>You can close this window now.</p>
            <p><strong>Note:</strong> Token expires at 6 AM IST daily.</p>
        </body>
        </html>
        """
        
        # Shutdown flask after response
        shutdown_func = request.environ.get('werkzeug.server.shutdown')
        if shutdown_func:
            shutdown_func()
            
        return html
        
    except Exception as e:
        return f"Error generating session: {str(e)}", 500


def main():
    """Main authentication flow"""
    print("=" * 60)
    print("ZERODHA KITE CONNECT AUTHENTICATION")
    print("=" * 60)
    
    if kite_config.api_key == "your_api_key_here":
        print("\n❌ ERROR: Please configure your API credentials first!")
        print("\nEdit config/kite_config.py and set:")
        print("  - api_key")
        print("  - api_secret")
        print("\nOr set environment variables:")
        print("  - KITE_API_KEY")
        print("  - KITE_API_SECRET")
        return
    
    login_url = get_login_url()
    
    print(f"\n1. Opening browser for Kite login...")
    print(f"   URL: {login_url}")
    
    # Open browser
    webbrowser.open(login_url)
    
    print("\n2. After login, you'll be redirected to callback...")
    print("   Waiting for callback on http://127.0.0.1:5000/callback")
    
    # Start Flask server to receive callback
    app.run(host='127.0.0.1', port=5000, debug=False)
    
    if access_token:
        print("\n✓ Access token saved successfully!")
        print(f"  Token: {access_token[:20]}...")
    else:
        print("\n❌ Failed to get access token")


if __name__ == "__main__":
    main()
