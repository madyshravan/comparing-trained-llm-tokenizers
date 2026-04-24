from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
print(tokenizer.tokenize("Hello, how are you? is it okay?"))

token_ids = tokenizer("Hello, how are you? is it okay?").input_ids
print(token_ids)

text = """
English and CAPITALIZATION
🎵 鸟
show_tokens False None elif == >= else: two tabs:"    " Three tabs: "       "
12.0*50=600
"""
for id in token_ids:
    print(tokenizer.decode(id))

colors = ["102;194;165", "252;141;98", "141;160;203", "231;138;195", "166;216;84", "255;217;47"]

def show_tokens(sentence: str, tokenizer_name: str):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    token_ids = tokenizer(sentence).input_ids
    print(f"Vocab length:{len(tokenizer)}")
    for idx, t in enumerate(token_ids):
        print(f'\x1b[0;30;48;2;{colors[idx % len(colors)]}m' + tokenizer.decode(t) + '\x1b[0m', end=' ')

show_tokens("Hello, how are you? is it okay?", "bert-base-uncased")