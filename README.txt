1. 本地接口：
uvicorn services.retriever_api:app --host 127.0.0.1 --port 8000

2. 连接公网：
F:\cloudflare>
.\cloudflared.exe tunnel --url http://127.0.0.1:8000 --protocol http2

3.coze工作流：
copy公网网址到工作流，修改http请求并运行工作流

# 阶段性检查
python scripts/06_build_context.py --index .\out\faiss_index.bin --idmap .\out\faiss_id_map.jsonl --chunks .\out\chunks_v6.embedded.jsonl --model BAAI/bge-m3 --query "序厅弹幕屏是干什么的？" --topk 8 --threshold 0.15 --merge_by_section 1 --out .\out\context_001.json
