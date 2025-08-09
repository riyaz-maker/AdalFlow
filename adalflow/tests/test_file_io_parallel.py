import multiprocessing
import json
import os
import random
import time
import pytest

from adalflow.utils.file_io import append_to_jsonl, load_jsonl


def create_test_payload(process_id: int) -> dict:
    """Generates a semi-complex dictionary payload for a given process."""
    return {
        "process_id": process_id,
        "timestamp": time.time(),
        "random_value": random.random(),
        "metadata": {
            "source": f"worker_{process_id}",
            "is_test": True,
        },
        "data_payload": [i for i in range(process_id, process_id + 5)],
    }


# The function each parallel worker will execute
def concurrent_writer_worker(filepath: str, payload: dict):
    """
    A worker that simulates a realistic workload by pausing for a random duration
    before writing its payload to the jsonl file.
    """
    # Simulate uneven workload with a random sleep
    time.sleep(random.uniform(0.01, 0.05))
    try:
        append_to_jsonl(filepath, payload)
    except Exception as e:
        # If any worker fails, we need to know.
        print(f"WORKER ERROR in process {os.getpid()}: {e}")


@pytest.mark.parametrize("num_processes", [20])
def test_append_to_jsonl_high_contention(tmpdir, num_processes):
    """
    Tests append_to_jsonl under high contention to ensure data integrity.

    This test spawns multiple processes that all attempt to write to the same file
    concurrently with random delays.
    It then performs a check to ensure no data was corrupted.
    """
    output_file = os.path.join(str(tmpdir), "high_contention_test.jsonl")

    # 1. Prepare the data payloads for each process.
    # We store the original payloads to compare against the final output
    original_payloads = [create_test_payload(i) for i in range(num_processes)]

    # 2. Spawn processes to write concurrently.
    processes = []
    for i in range(num_processes):
        payload = original_payloads[i]
        process = multiprocessing.Process(
            target=concurrent_writer_worker, args=(output_file, payload)
        )
        processes.append(process)
        process.start()

    # 3. Wait for all child processes to complete.
    for process in processes:
        process.join(timeout=10)  # Add a timeout to prevent hanging tests
        assert (
            process.exitcode == 0
        ), f"Process {process.pid} exited with non-zero code."

    # 4. Perform rigorous verification.
    # Ensure the output file was actually created
    assert os.path.exists(output_file), "Output file was not created."

    # Load the results from the jsonl file
    results_from_file = load_jsonl(output_file)

    assert (
        len(results_from_file) == num_processes
    ), f"Expected {num_processes} records, but found {len(results_from_file)}."

    # Perform data integrity check.
    # To compare content, we sort both lists of dictionaries. Since dictionaries are not directly sortable,
    # we convert them to a canonical string representation.

    # Helper to create a sortable, canonical representation of each dict
    def to_canonical_string(d):
        return json.dumps(d, sort_keys=True)

    sorted_original_payloads = sorted(original_payloads, key=to_canonical_string)
    sorted_results_from_file = sorted(results_from_file, key=to_canonical_string)

    assert (
        sorted_original_payloads == sorted_results_from_file
    ), "Data corruption detected: The content of the written file does not match the original data."
