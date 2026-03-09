import firebase_admin
from firebase_admin import credentials, firestore, auth
import os
import json

# Initialize Firebase Admin SDK
# On Cloud: Use FIREBASE_CREDENTIALS environment variable (JSON string)
# Locally: Use serviceAccountKey.json file

firebase_creds_json = os.environ.get('FIREBASE_CREDENTIALS')

if firebase_creds_json:
    try:
        cred_dict = json.loads(firebase_creds_json)
        cred = credentials.Certificate(cred_dict)
        firebase_admin.initialize_app(cred)
        db = firestore.client()
        print("Firebase Admin SDK initialized from environment variable.")
    except Exception as e:
        print(f"Error initializing Firebase from environment variable: {e}")
        db = None
else:
    cred_path = "serviceAccountKey.json"
    if os.path.exists(cred_path):
        cred = credentials.Certificate(cred_path)
        firebase_admin.initialize_app(cred)
        db = firestore.client()
        print(f"Firebase Admin SDK initialized from {cred_path}.")
    else:
        print(f"WARNING: {cred_path} not found and FIREBASE_CREDENTIALS env var not set. Firebase functionality will not work.")
        db = None
