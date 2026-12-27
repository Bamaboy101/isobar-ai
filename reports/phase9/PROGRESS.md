2026-12-26T23:14:46Z phase9: PREREG written; IEM screen started
2026-12-26T23:17:26Z pilot kernel (VIDP) pushed to Kaggle
2026-12-27T01:08:01Z screen done: 82/111 qualify, 60 selected (data/phase9_cities.csv)
2026-12-27T01:08:11Z full training kernel pushed (60 cities, est. 65-70 min)
2026-12-27T03:06:18Z kernel still running after 2 h (likely Open-Meteo rate-limit pauses)
2026-12-27T04:06:48Z 35/60 cities done; ~200-400 s per city on Kaggle (pilot was 62 s); ~1.7 h left
2026-12-27T04:08:53Z midnight-DST cutoff bug fixed (data.cutoff_utc); retry kernel pushed for HECA SCEL SGAS
2026-12-27T06:05:53Z main kernel stalled at LGAV (city 36) for ~2 h; per-city watchdog added; part-a (33 cities) and part-b (24 cities) kernels pushed
2026-12-27T08:53:04Z part-a complete (CYVR timed out twice); CYVR kernel pushed
2026-12-27T08:57:07Z CYVR complete; all 60 trained
2026-12-27T08:57:23Z scored: 57/60 pass; applying to models, cities.csv, history
2026-12-27T09:00:48Z tests 12/12 OK; full forecast run started
2026-12-27T09:25:31Z forecast run: 103 ok, 0 errors; committing
