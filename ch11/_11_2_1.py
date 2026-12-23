def my_decorator(func):
    def wrapper():
        print("装饰器中的额外功能")
        func()  # 调用原有函数
    return wrapper

@my_decorator
def say_hello():
    print("Hello!")

say_hello()
