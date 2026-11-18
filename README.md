# 💬 ChatGPT Bot

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![PyQt5](https://img.shields.io/badge/GUI-PyQt5-41CD52?logo=qt&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-gpt--3.5--turbo-412991?logo=openai&logoColor=white)

A desktop chatbot with a PyQt5 interface, powered by OpenAI's `gpt-3.5-turbo` Chat Completions API. It keeps the conversation history, so follow-up questions have context, and it types the answers out character by character.

## ✨ Features

- **Chat GUI** built with PyQt5: a read-only conversation view, an input box and a Send button
- **Multi-tab window** with four tabs (`User 1` … `User 4`)
- **Conversation memory:** the full message history is sent with every request
- **Token counting** with `tiktoken`. When the history passes 4,000 tokens, the oldest messages are trimmed
- **Typing animation** for the bot's replies
- **Configurable system prompt.** By default the bot answers only when it is sure and otherwise says "I don't know"

## 🧠 How It Works

1. `ChatBot2` holds the message list, starting with the system prompt.
2. Each user message is appended and the list is sent to `openai.ChatCompletion.create` (`gpt-3.5-turbo`, temperature 0.8).
3. The reply is appended to the history and shown in the window with a typing effect.
4. `num_tokens_from_messages` estimates the history size with `tiktoken`. When it exceeds 4,000 tokens, the oldest messages are dropped.

## 📁 Repository Structure

```
.
├── main.py              # GUI and chatbot logic
├── requrements.txt      # Dependencies
└── README.md
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- An [OpenAI API key](https://platform.openai.com/api-keys)

### Installation

```bash
git clone https://github.com/mbsoroush/ChatGPTBot.git
cd ChatGPTBot
pip install -r requrements.txt
```

### Configuration

Open `main.py` and set your own OpenAI API key near the bottom of the file:

```python
openai.api_key = 'YOUR_API_KEY'
```

> ⚠️ Never commit your real key to a public repository.

### Run

```bash
python main.py
```

> **Note:** the project is pinned to `openai==0.27.8`, which uses the legacy `openai.ChatCompletion` interface. It will not work with `openai>=1.0`, so keep the pinned version or migrate the code to the new client.

## 🛠️ Tech Stack

- [PyQt5](https://pypi.org/project/PyQt5/) for the GUI
- [OpenAI API](https://platform.openai.com/docs) for the language model
- [tiktoken](https://github.com/openai/tiktoken) for token counting
