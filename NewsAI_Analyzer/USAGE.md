# NewsAI_Analyzer 使用指南

## 快速启动

### 方法1：使用批处理文件（推荐）
双击 `start_api.bat` 文件即可启动API服务

### 方法2：命令行启动
```bash
python main.py api
```

## 可用命令

| 命令 | 说明 |
|------|------|
| `python main.py api` | 启动API服务（推荐） |
| `python main.py init` | 仅初始化系统 |
| `python main.py crawl` | 启动新闻爬取 |
| `python main.py process` | 处理爬取的数据 |
| `python main.py analyze` | 分析新闻数据 |
| `python main.py recommend` | 更新推荐模型 |
| `python main.py all` | 运行完整流程 |

## API服务地址

启动后可以通过以下地址访问：

- 本地地址：http://localhost:5001
- 健康检查：http://localhost:5001/api/health
- API文档：http://localhost:5001/api/docs

## 注意事项

1. 首次运行可能需要下载模型，请耐心等待
2. 确保已安装所有依赖：`pip install -r requirements.txt`
3. 如遇到端口冲突，可在config.json中修改端口设置