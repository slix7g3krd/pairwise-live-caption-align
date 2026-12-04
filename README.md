# pairwise-live-caption-align

## 领域

应用开发

## 主题

实时字幕对齐与修订

## 说明

对齐按音频时钟、修订按用户锁定、缓存按窗口滑出。

## 目录

- `ai/__init__.py`
- `ai/caption.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_caption.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
