from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pymysql
import asyncio
import joblib
import json
import numpy as np
import pandas as pd
from typing import List, Optional

# ─────────────────────────────────────────────
#  Load model + feature list once at startup
# ─────────────────────────────────────────────
MODEL_PATH   = "/home/tdt/professor mohanad sarhan.joblib"
SCHEMA_PATH  = "/home/tdt/feature_names_mohanad.json"

clf = joblib.load(MODEL_PATH)

with open(SCHEMA_PATH) as f:
    schema = json.load(f)

FEATURE_COLS = schema["feature_columns_expected_by_model"]   # 37 columns, exact order
print(f"[AI] Model loaded. Expecting {len(FEATURE_COLS)} features.")

# ─────────────────────────────────────────────
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
#  Pydantic model — unchanged from your original
# ─────────────────────────────────────────────
class FlowData(BaseModel):
    source_file: int
    IPV4_SRC_ADDR: str
    L4_SRC_PORT: Optional[int] = 0
    IPV4_DST_ADDR: str
    L4_DST_PORT: Optional[int] = 0
    PROTOCOL: Optional[int] = 0
    L7_PROTO: Optional[float] = 0.0
    IN_BYTES: Optional[int] = 0
    IN_PKTS: Optional[int] = 0
    OUT_BYTES: Optional[int] = 0
    OUT_PKTS: Optional[int] = 0
    TCP_FLAGS: Optional[int] = 0
    CLIENT_TCP_FLAGS: Optional[int] = 0
    SERVER_TCP_FLAGS: Optional[int] = 0
    FLOW_DURATION_MILLISECONDS: Optional[int] = 0
    DURATION_IN: Optional[int] = 0
    DURATION_OUT: Optional[int] = 0
    MIN_TTL: Optional[int] = 0
    MAX_TTL: Optional[int] = 0
    LONGEST_FLOW_PKT: Optional[int] = 0
    SHORTEST_FLOW_PKT: Optional[int] = 0
    MIN_IP_PKT_LEN: Optional[int] = 0
    MAX_IP_PKT_LEN: Optional[int] = 0
    SRC_TO_DST_SECOND_BYTES: Optional[float] = 0.0
    DST_TO_SRC_SECOND_BYTES: Optional[float] = 0.0
    RETRANSMITTED_IN_BYTES: Optional[int] = 0
    RETRANSMITTED_IN_PKTS: Optional[int] = 0
    RETRANSMITTED_OUT_BYTES: Optional[int] = 0
    RETRANSMITTED_OUT_PKTS: Optional[int] = 0
    SRC_TO_DST_AVG_THROUGHPUT: Optional[float] = 0.0
    DST_TO_SRC_AVG_THROUGHPUT: Optional[float] = 0.0
    NUM_PKTS_UP_TO_128_BYTES: Optional[int] = 0
    NUM_PKTS_128_TO_256_BYTES: Optional[int] = 0
    NUM_PKTS_256_TO_512_BYTES: Optional[int] = 0
    NUM_PKTS_512_TO_1024_BYTES: Optional[int] = 0
    NUM_PKTS_1024_TO_1514_BYTES: Optional[int] = 0
    TCP_WIN_MAX_IN: Optional[int] = 0
    TCP_WIN_MAX_OUT: Optional[int] = 0
    ICMP_TYPE: Optional[int] = 0
    ICMP_IPV4_TYPE: Optional[int] = 0
    DNS_QUERY_ID: Optional[int] = 0
    DNS_QUERY_TYPE: Optional[int] = 0
    DNS_TTL_ANSWER: Optional[int] = 0
    FTP_COMMAND_RET_CODE: Optional[int] = 0
    Label: Optional[int] = 0
    Attack: Optional[str] = "Benign"


def get_db_connection():
    return pymysql.connect(
        host='127.0.0.1',
        user='netflow_user',
        password='netflow_pass_123',
        database='training_data',
        cursorclass=pymysql.cursors.DictCursor
    )


# ─────────────────────────────────────────────
#  AI prediction helper
# ─────────────────────────────────────────────
def run_prediction(flow_dict: dict) -> dict:
    """
    Pull exactly the 37 feature columns the model was trained on,
    in the exact order stored in feature_names_mohanad.json,
    then return label (0/1) and confidence score.
    """
    row = {}
    for col in FEATURE_COLS:
        val = flow_dict.get(col, 0)
        try:
            row[col] = float(val)
        except (TypeError, ValueError):
            row[col] = 0.0

    # Replace inf / nan that could sneak in from NFStream
    df_row = pd.DataFrame([row])[FEATURE_COLS]
    df_row = df_row.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    label      = int(clf.predict(df_row)[0])
    confidence = float(clf.predict_proba(df_row)[0][label])

    return {"label": label, "confidence": confidence}


# ─────────────────────────────────────────────
#  WebSocket manager
# ─────────────────────────────────────────────
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                pass


manager = ConnectionManager()


@app.websocket("/ws/dashboard")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)


# ─────────────────────────────────────────────
#  Main endpoint — now with AI
# ─────────────────────────────────────────────
@app.post("/api/flows")
async def receive_flow(flow: FlowData):
    flow_data = flow.dict()

    # ── AI PREDICTION ──────────────────────────
    prediction = run_prediction(flow_data)
    flow_data["ai_label"]      = prediction["label"]       # 0 = Benign, 1 = Attack
    flow_data["ai_confidence"] = prediction["confidence"]

    # Terminal alert (visible when you run uvicorn)
    src  = flow_data["IPV4_SRC_ADDR"]
    dst  = flow_data["IPV4_DST_ADDR"]
    conf = prediction["confidence"] * 100
    if prediction["label"] == 1:
        print(f"\033[91m[ATTACK] {src} -> {dst}  |  confidence: {conf:.1f}%\033[0m")
    else:
        print(f"\033[92m[BENIGN] {src} -> {dst}  |  confidence: {conf:.1f}%\033[0m")
    # ───────────────────────────────────────────

    # Save to DB (ai_label + ai_confidence columns must exist in your table,
    # or remove them from flow_data before inserting if you haven't added them yet)
    db_data = {k: v for k, v in flow_data.items()
               if k not in ("ai_label", "ai_confidence")}   # safe fallback

    connection = get_db_connection()
    try:
        with connection.cursor() as cursor:
            columns      = ", ".join(db_data.keys())
            placeholders = ", ".join(["%s"] * len(db_data))
            sql = f"INSERT INTO network_flows ({columns}) VALUES ({placeholders})"
            cursor.execute(sql, list(db_data.values()))
        connection.commit()
    except Exception as e:
        print(f"Database Error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        connection.close()

    await manager.broadcast(flow_data)   # dashboard gets ai_label + ai_confidence too
    return {"status": "processed", "ai_label": prediction["label"],
            "ai_confidence": prediction["confidence"]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)