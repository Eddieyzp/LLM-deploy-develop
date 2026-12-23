from langchain.document_loaders import TextLoader
loader = TextLoader("./tsinghua.txt", "utf-8")
pages = loader.load_and_split()


from langchain.text_splitter import CharacterTextSplitter
chunk_size = 60       #每段字数长度
chunk_overlap = 3      #重叠的字数
text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap,separator = "。")	#注意这里分隔符的设计
split_docs_CTS = text_splitter.split_documents(pages)
print((split_docs_CTS)) # 11
