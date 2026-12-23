import time
import json
import logging
import configparser
import requests
from typing import Optional, List, Dict, Mapping, Any

from langchain_core.language_models.llms import LLM
from langchain_core.globals import set_llm_cache
from langchain_core.caches import InMemoryCache

logging.basicConfig(level=logging.INFO)
set_llm_cache(InMemoryCache())


class LiteLLMChat(LLM):
    # 已补全完整 IP、端口与接口路径
    url: str = "http://192.168.0.2:4000/v1/chat/completions"
    api_key: str = "sk-mEARa7mDA30npds1o8p3KA"
    model_name: str = "openai/qwen4"  # 可切换为 "openai/deepseek-v4.1-flash-1214"
    max_tokens: int = 1024
    timeout: int = 120
    history: List[Dict[str, str]] = []

    @property
    def _llm_type(self) -> str:
        return "litellm_openai_compatible"

    def _construct_payload(self, prompt: str, stop: Optional[List[str]] = None) -> Dict[str, Any]:
        """构造符合 OpenAI 兼容协议的请求体"""
        messages = list(self.history)
        messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": 0.1,
        }
        if stop:
            payload["stop"] = stop
        return payload

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """发送带鉴权头的 POST 请求"""
        headers = {
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response = requests.post(
            self.url,
            headers=headers,
            json=payload,
            timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        """执行模型调用并更新多轮对话历史"""
        payload = self._construct_payload(prompt=prompt, stop=stop)
        logging.debug(f"Request payload: {json.dumps(payload, ensure_ascii=False)}")

        response_data = self._post(payload)
        assistant_reply = response_data["choices"][0]["message"]["content"]

        # 更新多轮对话上下文
        self.history.append({"role": "user", "content": prompt})
        self.history.append({"role": "assistant", "content": assistant_reply})

        return assistant_reply

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        """返回模型标识参数（用于 LangChain 缓存键生成）"""
        return {
            "url": self.url,
            "model_name": self.model_name,
            "max_tokens": self.max_tokens
        }


if __name__ == "__main__":
    llm = LiteLLMChat(
        url="http://192.168.0.2:4000/v1/chat/completions",
        api_key="sk-mEARa7mDA30npds1o8p3KA",
        # model_name="openai/qwen4",  # 测 DeepSeek 时改为 "openai/deepseek-v4.1-flash-1214"
        model_name="openai/deepseek-v4.1-flash-1214",  # 测 DeepSeek 时改为 ""
        max_tokens=1024,
        timeout=120
    )

    print(f"已连接服务: {llm.url} | 当前模型: {llm.model_name}")
    print("输入 'clear' 清空历史对话，输入 'exit' 退出。\n")

    while True:
        human_input = input("Human: ").strip()
        if not human_input:
            continue
        if human_input.lower() == "exit":
            break
        if human_input.lower() == "clear":
            llm.history = []
            print("System: 对话历史已清空。\n")
            continue

        begin_time = time.time() * 1000
        try:
            response = llm.invoke(human_input)
            end_time = time.time() * 1000
            used_time = round(end_time - begin_time, 3)
            logging.info(f"{llm.model_name} process time: {used_time}ms")
            print(f"Assistant: {response}\n")
        except requests.exceptions.HTTPError as e:
            print(f"❌ HTTP 请求错误: {e.response.status_code} - {e.response.text}\n")
        except Exception as e:
            print(f"❌ 调用异常: {e}\n")
