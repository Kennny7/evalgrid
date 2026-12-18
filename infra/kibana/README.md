# Kibana Setup Guide for EvalGrid

1. Start the ELK stack profile:
   ```powershell
   docker compose --profile elk up -d
   ```
2. Open `http://localhost:35601` in your browser.
3. Navigate to **Stack Management -> Data Views -> Create data view**.
4. Set:
   - **Name**: `EvalGrid Logs`
   - **Index pattern**: `evalgrid-logs-*`
   - **Timestamp field**: `@timestamp`
5. Open **Analytics -> Discover** and try these KQL queries:
   - Dynamic LLM parameter changes: `event: "llm.adapted"`
   - Drift alerts fired: `event: "drift.alert_triggered"`
   - Evaluations scored: `event: "eval.completed"`
   - Pairwise A/B regression runs: `event: "ab.completed"`
   - Failed or slow requests: `level: "WARNING" or level: "ERROR"`
