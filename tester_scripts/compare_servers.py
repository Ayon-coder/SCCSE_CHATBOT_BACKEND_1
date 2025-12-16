"""
Server Comparison Test Script
=============================
Compares response times between server.py (port 8000) and temp.py (port 8001).
"""

import asyncio
import statistics
import time
from dataclasses import dataclass

import httpx

# =============================================================================
# Configuration
# =============================================================================

SERVER_A_URL = "http://localhost:8000"  # Original server (server.py)
SERVER_B_URL = "http://localhost:8001"  # AsyncChat server (temp.py)
NUM_ITERATIONS = 3
TIMEOUT_SECONDS = 60.0

TEST_MESSAGES = [
    "What is Python?",
    "Explain machine learning briefly.",
    "What are the benefits of async programming?",
    "How does a neural network work?",
    "What is the difference between SQL and NoSQL?",
]


@dataclass
class TestResult:
    """Single test result."""
    message: str
    time_to_first_byte_ms: float
    total_time_ms: float
    response_length: int
    chunks: int
    success: bool
    error: str | None = None


@dataclass
class AggregateStats:
    """Aggregate statistics for a test run."""
    total_requests: int
    successful: int
    failed: int
    avg_ttfb_ms: float
    min_ttfb_ms: float
    max_ttfb_ms: float
    avg_total_ms: float
    min_total_ms: float
    max_total_ms: float
    std_dev_ttfb_ms: float
    std_dev_total_ms: float


async def test_streaming_endpoint(
    client: httpx.AsyncClient,
    server_url: str,
    message: str,
    history: list[dict] | None = None,
) -> TestResult:
    """Test the /chat streaming endpoint."""
    payload = {
        "message": message,
        "history": history or [],
    }
    
    start_time = time.perf_counter()
    first_byte_time = None
    chunks = 0
    response_text = ""
    
    try:
        async with client.stream("POST", f"{server_url}/chat", json=payload) as response:
            response.raise_for_status()
            
            async for chunk in response.aiter_text():
                if first_byte_time is None:
                    first_byte_time = time.perf_counter()
                chunks += 1
                response_text += chunk
        
        total_time = time.perf_counter()
        
        ttfb = (first_byte_time - start_time) * 1000 if first_byte_time else 0
        total = (total_time - start_time) * 1000
        
        return TestResult(
            message=message,
            time_to_first_byte_ms=ttfb,
            total_time_ms=total,
            response_length=len(response_text),
            chunks=chunks,
            success=True,
        )
        
    except Exception as exc:
        total_time = time.perf_counter()
        return TestResult(
            message=message,
            time_to_first_byte_ms=0,
            total_time_ms=(total_time - start_time) * 1000,
            response_length=0,
            chunks=0,
            success=False,
            error=str(exc),
        )


async def run_test_suite(
    name: str,
    server_url: str,
    messages: list[str],
    num_iterations: int = 1,
    verbose: bool = True,
) -> tuple[str, list[TestResult], AggregateStats | None]:
    """Run a complete test suite against a server."""
    if verbose:
        print(f"\n{'='*60}")
        print(f"Running: {name}")
        print(f"{'='*60}")
    
    results: list[TestResult] = []
    
    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
        # Warmup request
        if verbose:
            print("Warming up server...")
        await test_streaming_endpoint(client, server_url, "Hello")
        await asyncio.sleep(0.5)
        
        for iteration in range(num_iterations):
            if verbose and num_iterations > 1:
                print(f"\nIteration {iteration + 1}/{num_iterations}")
            
            for i, message in enumerate(messages, 1):
                if verbose:
                    print(f"  [{i}/{len(messages)}] Testing: {message[:40]}...")
                result = await test_streaming_endpoint(client, server_url, message)
                results.append(result)
                
                if verbose:
                    if result.success:
                        print(f"         TTFB: {result.time_to_first_byte_ms:.1f}ms | "
                              f"Total: {result.total_time_ms:.1f}ms | "
                              f"Chunks: {result.chunks}")
                    else:
                        print(f"         FAILED: {result.error}")
                
                await asyncio.sleep(0.3)
    
    # Calculate aggregate stats
    successful_results = [r for r in results if r.success]
    
    if not successful_results:
        print("\nNo successful requests!")
        return name, results, None
    
    ttfb_values = [r.time_to_first_byte_ms for r in successful_results]
    total_values = [r.total_time_ms for r in successful_results]
    
    stats = AggregateStats(
        total_requests=len(results),
        successful=len(successful_results),
        failed=len(results) - len(successful_results),
        avg_ttfb_ms=statistics.mean(ttfb_values),
        min_ttfb_ms=min(ttfb_values),
        max_ttfb_ms=max(ttfb_values),
        avg_total_ms=statistics.mean(total_values),
        min_total_ms=min(total_values),
        max_total_ms=max(total_values),
        std_dev_ttfb_ms=statistics.stdev(ttfb_values) if len(ttfb_values) > 1 else 0,
        std_dev_total_ms=statistics.stdev(total_values) if len(total_values) > 1 else 0,
    )
    
    return name, results, stats


def print_stats(name: str, stats: AggregateStats | None):
    """Print statistics for a test run."""
    print(f"\n{name} Results:")
    print("-" * 40)
    
    if stats is None:
        print("  No data available")
        return
    
    print(f"  Requests: {stats.successful}/{stats.total_requests} successful")
    print(f"\n  Time to First Byte (TTFB):")
    print(f"    Average: {stats.avg_ttfb_ms:.1f}ms")
    print(f"    Min:     {stats.min_ttfb_ms:.1f}ms")
    print(f"    Max:     {stats.max_ttfb_ms:.1f}ms")
    print(f"    Std Dev: {stats.std_dev_ttfb_ms:.1f}ms")
    print(f"\n  Total Response Time:")
    print(f"    Average: {stats.avg_total_ms:.1f}ms")
    print(f"    Min:     {stats.min_total_ms:.1f}ms")
    print(f"    Max:     {stats.max_total_ms:.1f}ms")
    print(f"    Std Dev: {stats.std_dev_total_ms:.1f}ms")


def print_comparison(stats1: tuple[str, AggregateStats | None], stats2: tuple[str, AggregateStats | None]):
    """Print side-by-side comparison."""
    name1, s1 = stats1
    name2, s2 = stats2
    
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")
    
    if s1 is None or s2 is None:
        print("Cannot compare - missing data")
        return
    
    print(f"\n{'Metric':<25} {name1:<15} {name2:<15} {'Diff':<10}")
    print("-" * 65)
    
    def compare(label: str, v1: float, v2: float):
        diff = v2 - v1
        pct = ((v2 - v1) / v1 * 100) if v1 != 0 else 0
        sign = "+" if diff > 0 else ""
        winner = "←" if v1 < v2 else "→" if v2 < v1 else "="
        print(f"{label:<25} {v1:<15.1f} {v2:<15.1f} {sign}{diff:.1f}ms ({sign}{pct:.1f}%) {winner}")
    
    compare("Avg TTFB (ms)", s1.avg_ttfb_ms, s2.avg_ttfb_ms)
    compare("Min TTFB (ms)", s1.min_ttfb_ms, s2.min_ttfb_ms)
    compare("Max TTFB (ms)", s1.max_ttfb_ms, s2.max_ttfb_ms)
    print()
    compare("Avg Total (ms)", s1.avg_total_ms, s2.avg_total_ms)
    compare("Min Total (ms)", s1.min_total_ms, s2.min_total_ms)
    compare("Max Total (ms)", s1.max_total_ms, s2.max_total_ms)
    
    print("\n← = First is faster | → = Second is faster | = = Equal")


async def check_server_health(server_url: str, name: str) -> dict | None:
    """Check if a server is running and return its health data."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{server_url}/health")
            if response.status_code == 200:
                data = response.json()
                print(f"  {name}: ✓ Running")
                gen_method = data.get('services', {}).get('generation_method', 'Standard')
                print(f"    Generation Method: {gen_method}")
                return data
    except Exception as exc:
        print(f"  {name}: ✗ Not reachable ({exc})")
    return None


async def main():
    """Run A/B comparison test between both servers."""
    print("="*60)
    print("A/B SERVER COMPARISON TEST")
    print("="*60)
    print(f"\nServer A (Original):  {SERVER_A_URL}")
    print(f"Server B (AsyncChat): {SERVER_B_URL}")
    print(f"Test Messages: {len(TEST_MESSAGES)}")
    print(f"Iterations per server: {NUM_ITERATIONS}")
    print(f"Total requests per server: {len(TEST_MESSAGES) * NUM_ITERATIONS}")
    
    # Check both servers
    print("\nChecking server health...")
    health_a = await check_server_health(SERVER_A_URL, "Server A (Original)")
    health_b = await check_server_health(SERVER_B_URL, "Server B (AsyncChat)")
    
    if not health_a and not health_b:
        print("\n✗ ERROR: No servers are running!")
        print("\nPlease start the servers:")
        print("  Terminal 1: python server.py      (port 8000)")
        print("  Terminal 2: python temp.py        (port 8001)")
        return
    
    if not health_a:
        print("\n⚠ WARNING: Server A (Original) not running, testing only Server B")
    if not health_b:
        print("\n⚠ WARNING: Server B (AsyncChat) not running, testing only Server A")
    
    results_a = None
    results_b = None
    stats_a = None
    stats_b = None
    
    # Test Server A
    if health_a:
        _, results_a, stats_a = await run_test_suite(
            name="Server A (Original - generate_content_stream)",
            server_url=SERVER_A_URL,
            messages=TEST_MESSAGES,
            num_iterations=NUM_ITERATIONS,
        )
    
    # Test Server B
    if health_b:
        _, results_b, stats_b = await run_test_suite(
            name="Server B (AsyncChat - send_message_stream)",
            server_url=SERVER_B_URL,
            messages=TEST_MESSAGES,
            num_iterations=NUM_ITERATIONS,
        )
    
    # Print individual stats
    if stats_a:
        print_stats("Server A (Original)", stats_a)
    if stats_b:
        print_stats("Server B (AsyncChat)", stats_b)
    
    # Print comparison
    if stats_a and stats_b:
        print_comparison(("Original", stats_a), ("AsyncChat", stats_b))
        
        # Final verdict
        print(f"\n{'='*60}")
        print("VERDICT")
        print(f"{'='*60}")
        
        ttfb_winner = "Original" if stats_a.avg_ttfb_ms < stats_b.avg_ttfb_ms else "AsyncChat"
        ttfb_diff = abs(stats_a.avg_ttfb_ms - stats_b.avg_ttfb_ms)
        ttfb_pct = (ttfb_diff / max(stats_a.avg_ttfb_ms, stats_b.avg_ttfb_ms)) * 100
        
        total_winner = "Original" if stats_a.avg_total_ms < stats_b.avg_total_ms else "AsyncChat"
        total_diff = abs(stats_a.avg_total_ms - stats_b.avg_total_ms)
        total_pct = (total_diff / max(stats_a.avg_total_ms, stats_b.avg_total_ms)) * 100
        
        print(f"\n  Time to First Byte: {ttfb_winner} wins by {ttfb_diff:.1f}ms ({ttfb_pct:.1f}% faster)")
        print(f"  Total Response Time: {total_winner} wins by {total_diff:.1f}ms ({total_pct:.1f}% faster)")
        
        if ttfb_winner == total_winner:
            print(f"\n  ★ Overall Winner: {ttfb_winner}")
        else:
            print(f"\n  ★ Mixed Results: {ttfb_winner} has faster TTFB, {total_winner} has faster total time")


async def test_single_server(server_url: str, name: str):
    """Test a single server."""
    print("="*60)
    print(f"SINGLE SERVER TEST: {name}")
    print("="*60)
    
    health = await check_server_health(server_url, name)
    if not health:
        print(f"\n✗ ERROR: {name} is not running at {server_url}")
        return
    
    _, _, stats = await run_test_suite(
        name=name,
        server_url=server_url,
        messages=TEST_MESSAGES,
        num_iterations=NUM_ITERATIONS,
    )
    
    print_stats(name, stats)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "a":
            asyncio.run(test_single_server(SERVER_A_URL, "Server A (Original)"))
        elif sys.argv[1] == "b":
            asyncio.run(test_single_server(SERVER_B_URL, "Server B (AsyncChat)"))
        else:
            print("Usage: python compare_servers.py [a|b]")
            print("  No args: Compare both servers")
            print("  a: Test only Server A (port 8000)")
            print("  b: Test only Server B (port 8001)")
    else:
        asyncio.run(main())
