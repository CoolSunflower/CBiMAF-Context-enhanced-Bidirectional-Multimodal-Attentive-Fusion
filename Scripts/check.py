import py_compile
py_compile.compile('models.py', doraise=True)
print("models.py compiled successfully.")