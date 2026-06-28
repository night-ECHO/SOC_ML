import subprocess
import time
import os
import signal

# --- CONFIGURATION ---
# IMPORTANT: Run 'ip a' in your terminal to verify your interface name!
# It is usually 'enp0s3' or 'eth0' in VirtualBox.
INTERFACE = "enp0s3"  
OUTPUT_DIR = "/var/tmp/netflow_ml_dataset"
DURATION = 60  # How many seconds to record traffic

# Ensure the output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# The massive 43-feature template for Marius IoT v2 dataset replication
TEMPLATE = "%IPV4_SRC_ADDR %IPV4_DST_ADDR %L4_SRC_PORT %L4_DST_PORT %PROTOCOL %L7_PROTO %IN_BYTES %OUT_BYTES %IN_PKTS %OUT_PKTS %FLOW_DURATION_MILLISECONDS %TCP_FLAGS %CLIENT_TCP_FLAGS %SERVER_TCP_FLAGS %MIN_TTL %MAX_TTL %LONGEST_FLOW_PKT %SHORTEST_FLOW_PKT %MIN_IP_PKT_LEN %MAX_IP_PKT_LEN %SRC_TO_DST_SECOND_BYTES %DST_TO_SRC_SECOND_BYTES %RETRANSMITTED_IN_BYTES %RETRANSMITTED_IN_PKTS %RETRANSMITTED_OUT_BYTES %RETRANSMITTED_OUT_PKTS %SRC_TO_DST_AVG_THROUGHPUT %DST_TO_SRC_AVG_THROUGHPUT %NUM_PKTS_UP_TO_128_BYTES %NUM_PKTS_128_TO_256_BYTES %NUM_PKTS_256_TO_512_BYTES %NUM_PKTS_512_TO_1024_BYTES %NUM_PKTS_1024_TO_1514_BYTES %TCP_WIN_MAX_IN %TCP_WIN_MAX_OUT %ICMP_TYPE %ICMP_IPV4_TYPE %DNS_QUERY_ID %DNS_QUERY_TYPE %DNS_TTL_ANSWER %FTP_COMMAND_RET_CODE"

# Construct the nProbe command
nprobe_cmd = [
    "nprobe",
    "-i", INTERFACE,
    "-P", OUTPUT_DIR,
    "--csv-separator", ",",
    "--dont-nest-dump-dirs",
    "-T", TEMPLATE
]

print(f"[*] Starting nProbe packet capture on {INTERFACE}...")
print(f"[*] You have {DURATION} seconds to launch attacks/traffic from your host PC!")

# Start nProbe in the background
process = subprocess.Popen(nprobe_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

try:
    # Countdown timer so you know how much time is left
    for remaining in range(DURATION, 0, -1):
        print(f"    Time remaining: {remaining} seconds...", end="\r")
        time.sleep(1)
except KeyboardInterrupt:
    print("\n[*] Capture interrupted early by user.")

print("\n[*] Time is up! Stopping nProbe gracefully to flush CSV data to disk...")
# Safely terminate nProbe so it writes the final flows to the CSV
process.send_signal(signal.SIGINT)
process.wait()

print(f"[*] Success! Your ML dataset is ready in: {OUTPUT_DIR}")