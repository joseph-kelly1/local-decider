"""The request that free.py and llama.py time: ten questions, as strict JSON or as lines"""
S = {"type": "object", "properties": {"texts": {"type": "array", "items": {"type": "string"}, "minItems": 10, "maxItems": 10}}, "required": ["texts"]}
P = "Write 10 different questions that people type into a search engine about %s, 8 to 20 words each."; ABOUT = "history sport cooking travel health animals music money law space weather cars films school gardens computers".split()
