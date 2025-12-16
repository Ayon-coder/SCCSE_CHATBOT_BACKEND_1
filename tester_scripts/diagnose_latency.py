#!/usr/bin/env python3
"""
Latency Diagnostic Script
=========================
Measures TTFB for:
1. Single isolated request (Baseline)
2. Two concurrent requests (Serialization Check)
"""

import asyncio
import time
import aiohttp
import statistics

API_URL = "http://localhost:8000/chat"

async def make_request(session, req_id, query="Hello, this is a test.", start_event=None):
    if start_event:
        await start_event.wait()
    
    payload = {"message": query, "history": []}
    t_start = time.perf_counter()
    t_first = None
    
    try:
        async with session.post(API_URL, json=payload) as response:
            if response.status != 200:
                print(f"Req {req_id} failed: {response.status}")
                return None

            async for chunk in response.content.iter_any():
                if t_first is None:
                    t_first = time.perf_counter()
                    
            t_end = time.perf_counter()
            
            ttfb = (t_first - t_start) * 1000 if t_first else 0
            total = (t_end - t_start) * 1000
            print(f"Req {req_id}: TTFB={ttfb:.0f}ms, Total={total:.0f}ms")
            return ttfb
            
    except Exception as e:
        print(f"Req {req_id} error: {e}")
        return None

async def run_diagnostics():
    async with aiohttp.ClientSession() as session:
        print("\n--- TEST 1: Conversational (Should Skip RAG) ---")
        ttfb_1 = await make_request(session, 1, query="Hello there!")
        
        print("\n--- TEST 2: Knowledge Query (Triggers RAG) ---")
        ttfb_rag = await make_request(session, 2, query="What is SC-CSE?")

        print("\n--- TEST 3: Concurrent Knowledge Requests ---")
        start_event = asyncio.Event()
        task1 = asyncio.create_task(make_request(session, 3, query="Who founded SC-CSE?", start_event=start_event))
        task2 = asyncio.create_task(make_request(session, 4, query="What is the mission?", start_event=start_event))
        
        await asyncio.sleep(0.5)
        start_event.set()
        
        results = await asyncio.gather(task1, task2)
        ttfb_vals = [r for r in results if r is not None]
        
        if ttfb_vals:
            avg = statistics.mean(ttfb_vals)
            print(f"\nConcurrent RAG Average TTFB: {avg:.0f}ms")
            
            if ttfb_1 and ttfb_1 > 2000:
                print(">> ERROR: Conversational query too slow (RAG not skipped?)")
            
            if ttfb_rag and ttfb_rag > 3000:
                 print(">> WARN: Single RAG query > 3s.")
            
            if avg > 3000:
                 print(">> WARN: Concurrent RAG > 3s.")
            else:
                 print(">> SUCCESS: Latency within targets!")

if __name__ == "__main__":
    asyncio.run(run_diagnostics())
