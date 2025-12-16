"""
Cache Validation Test
=====================
Verifies that repeated requests are served instantly from cache.
"""
import asyncio
import time
import aiohttp

API_URL = "http://localhost:8000/chat"
QUESTION = "What is SC-CSE?"

async def make_request(session, idx):
    payload = {"message": QUESTION, "history": []}
    start = time.perf_counter()
    async with session.post(API_URL, json=payload) as response:
        # consume stream
        text = ""
        async for chunk in response.content.iter_any():
            text += chunk.decode()
        
        elapsed = (time.perf_counter() - start) * 1000
        cache_status = response.headers.get("X-Cache", "MISS")
        return idx, elapsed, cache_status

async def main():
    async with aiohttp.ClientSession() as session:
        print(f"1. Sending initial request (Cache Warmer)...")
        _id, time1, status1 = await make_request(session, 1)
        print(f"   Time: {time1:.0f} ms | Status: {status1}")
        
        print(f"\n2. Sending 5 parallel requests (Cache Validation)...")
        tasks = [make_request(session, i) for i in range(2, 7)]
        results = await asyncio.gather(*tasks)
        
        print("\nResults:")
        for r in results:
            print(f"   Req {r[0]}: {r[1]:.0f} ms | Status: {r[2]}")

if __name__ == "__main__":
    asyncio.run(main())
