import os
import argparse
import random
import time
from dataclasses import dataclass, field
import numpy as np
import copy
from nanovllm import LLM, SamplingParams

@dataclass
class Request:
    req_id: int = -1
    prompt: list[int] = field(default_factory=list)
    generation: list[int] = field(default_factory=list)
    submit_time: float = -1
    first_token_time: float = -1
    finish_time: float = -1
    
    @property
    def prompt_len(self) -> int:
        return len(self.prompt)
    
    @property
    def generation_len(self) -> int:
        return len(self.generation)
    
    @property
    def ttft(self) -> float:
        """time to first token"""
        return self.first_token_time - self.submit_time
    
    @property
    def tpot(self) -> float:
        """time per output token"""
        return (self.finish_time - self.first_token_time) / (self.generation_len - 1)
    
    @property
    def latency(self) -> float:
        return self.finish_time - self.submit_time
    
    def submit(self):
        self.submit_time = time.perf_counter()
        
    def generate_first_token(self):
        if self.first_token_time < 0:
            self.first_token_time = time.perf_counter()
        
    def finish(self, generation: list[int]):
        self.finish_time = time.perf_counter()
        self.generation = copy.deepcopy(generation)


def parse_args():
    parser = argparse.ArgumentParser(description="online benchmark for nano-vllm")
    parser.add_argument("--num_reqs", type=int, default=256, help="the number of requests to be processed")
    parser.add_argument("--request_rate", type=int, default=8, help="the number of requests arrived per second")
    parser.add_argument("--max_input_len", type=int, default=1024)
    parser.add_argument("--max_output_len", type=int, default=1024)
    
    return parser.parse_args()
    
def online_bench(
    llm: LLM,
    prompts: list[list[int]],
    sampling_params: list[SamplingParams],
    arrive_times: list[float],
):
    num_reqs_sent = 0
    requests: dict[int, Request] = {}
    start = time.perf_counter()
    while num_reqs_sent < num_reqs or not llm.is_finished():
        end = time.perf_counter()
        current = end - start
        while num_reqs_sent < num_reqs and arrive_times[num_reqs_sent] <= current:
            prompt = prompts[num_reqs_sent]
            sampling_param = sampling_params[num_reqs_sent]
            llm.add_request(prompt, sampling_param)
            
            req_id = llm.scheduler.waiting[-1].seq_id
            requests[req_id] = Request(req_id=req_id, prompt=prompt)
            requests[req_id].submit()
            num_reqs_sent += 1
            
        if llm.scheduler.waiting or llm.scheduler.running:
            outputs, num_tokens = llm.step()
            
            for req in llm.scheduler.running:
                requests[req.seq_id].generate_first_token()
                
            for req_id, generation in outputs:
                requests[req_id].finish(generation)
                
    end = time.perf_counter()
    total_time = end - start

    num_prompt_tokens = sum((req.prompt_len for req in requests.values()))
    num_generation_tokens = sum((req.generation_len for req in requests.values()))
    
    TTFT = sum((req.ttft for req in requests.values())) / num_reqs
    TPOT = sum((req.tpot for req in requests.values())) / num_reqs
    latency = sum((req.latency for req in requests.values())) / num_reqs
    throughput = num_generation_tokens / total_time
    
    metrics = {
        "num_generation_tokens": num_generation_tokens,
        "total_time": total_time,
        "avg_latency": latency,
        "TTFT": TTFT * 1000,
        "TPOT": TPOT * 1000,
        "throughput": throughput
    }
    
    return metrics
    
    
if __name__ == '__main__':
    args = parse_args()
    
    num_reqs = args.num_reqs
    request_rate = args.request_rate
    max_input_len = args.max_input_len
    max_output_len = args.max_output_len
    
    path = os.path.expanduser("~/checkpoints/Qwen3-4B-Instruct-2507")
    llm = LLM(model=path, enforce_eager=False, max_model_len=4096)
    prompts = [[random.randint(0, 10000) for _ in range(random.randint(100, max_input_len))] for _ in range(num_reqs)]
    sampling_params = [SamplingParams(temperature=0.7, ignore_eos=True, max_tokens=random.randint(100, max_output_len)) for _ in range(num_reqs)]
    
    # simulate online requests
    intervals = np.random.poisson(lam=1.0 / request_rate, size=num_reqs)
    arrive_times = np.cumsum(intervals, dtype=np.float32)
    
    metrics = online_bench(
        llm=llm,
        prompts=prompts,
        sampling_params=sampling_params,
        arrive_times=arrive_times
    )
    
    num_generation_tokens = metrics["num_generation_tokens"]
    total_time = metrics["total_time"]
    latency = metrics["avg_latency"]
    TTFT = metrics["TTFT"]
    TPOT = metrics["TPOT"]
    throughput = metrics["throughput"]
    
    print(f'Total: {num_generation_tokens} toks')
    print(f'Total Time: {total_time:.2f} s')
    print(f'Avg Latency: {latency:.2f} s')
    print(f'TTFT: {TTFT:.2f} ms')
    print(f'TPOT: {TPOT:.2f} ms/tok')
    print(f'Throughput: {throughput:.2f} toks/s')

    
