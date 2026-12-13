$env:VIRTUAL_ENV = "$env:USERPROFILE\contests\enveda_casmi_2026\.venv"
$env:PYTHONPATH = "$env:USERPROFILE\contests\enveda_casmi_2026\.venv\Lib\site-packages"
& "$env:USERPROFILE\AppData\Roaming\uv\python\cpython-3.13-windows-x86_64-none\python.exe" -m kaggle kernels push -p contests/casmi_2026/kernel_casmi_inference
