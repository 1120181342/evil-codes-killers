#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
华为5280HF服务器集群巡检系统
主入口脚本
"""

import os
import sys
import argparse
import logging
from datetime import datetime
from typing import Dict, Any, Optional

# 添加模块路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.ssh_client import SSHClient
from modules.hardware_checker import CheckStatus
from modules.concurrent_inspector import (
    ConcurrentInspector, ServerInspectionResult, InspectionProgress
)
from modules.excel_generator import ExcelReportGenerator
from modules.server_list_provider import (
    create_server_provider, ServerListProvider, ServerInfo
)


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    """
    设置日志配置
    
    Args:
        level: 日志级别
        log_file: 日志文件路径
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    # 创建日志格式
    log_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # 配置根日志器
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(log_format)
    root_logger.addHandler(console_handler)
    
    # 文件处理器（如果指定了日志文件）
    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(log_format)
        root_logger.addHandler(file_handler)
    
    # 减少第三方库的日志噪音
    logging.getLogger('paramiko').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('requests').setLevel(logging.WARNING)


def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载配置文件
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        Dict: 配置字典
    """
    default_config = {
        'ssh': {
            'port': 22,
            'username': 'root',
            'password': '',
            'timeout': 30,
            'max_retries': 3,
            'retry_delay': 5
        },
        'concurrency': {
            'max_workers': 50,
            'max_concurrent_connections': 50
        },
        'server_list': {
            'source': 'config_file',
            'config_path': './servers.txt'
        },
        'inspection': {
            'enabled_checks': ['power', 'disk', 'cpu', 'memory', 'fan'],
            'timeout_per_check': 10
        },
        'output': {
            'output_dir': './reports',
            'filename_template': 'inspection_report_{timestamp}.xlsx'
        }
    }
    
    if not config_path or not os.path.exists(config_path):
        logging.warning(f"配置文件不存在: {config_path}，使用默认配置")
        return default_config
    
    ext = os.path.splitext(config_path)[1].lower()
    
    try:
        if ext in ['.yaml', '.yml']:
            try:
                import yaml
                with open(config_path, 'r', encoding='utf-8') as f:
                    user_config = yaml.safe_load(f)
            except ImportError:
                logging.error("需要安装PyYAML来解析YAML配置文件")
                return default_config
        elif ext == '.json':
            import json
            with open(config_path, 'r', encoding='utf-8') as f:
                user_config = json.load(f)
        else:
            logging.warning(f"不支持的配置文件格式: {ext}，使用默认配置")
            return default_config
        
        # 深度合并配置
        def deep_merge(default: Dict, user: Dict) -> Dict:
            result = default.copy()
            for key, value in user.items():
                if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                    result[key] = deep_merge(result[key], value)
                else:
                    result[key] = value
            return result
        
        config = deep_merge(default_config, user_config)
        logging.info(f"成功加载配置文件: {config_path}")
        return config
        
    except Exception as e:
        logging.exception(f"加载配置文件失败: {e}，使用默认配置")
        return default_config


def progress_callback(progress: InspectionProgress) -> None:
    """
    进度回调函数
    
    Args:
        progress: 进度对象
    """
    percent = progress.progress_percent
    elapsed = progress.elapsed_seconds
    remaining = progress.estimated_remaining_seconds
    
    if remaining:
        remaining_str = f"{remaining:.0f}秒"
    else:
        remaining_str = "计算中..."
    
    bar_length = 50
    filled = int(bar_length * percent / 100)
    bar = '█' * filled + '░' * (bar_length - filled)
    
    sys.stdout.write(
        f"\r进度: [{bar}] {percent:.1f}% | "
        f"完成: {progress.completed_servers}/{progress.total_servers} | "
        f"运行中: {progress.current_running} | "
        f"已用: {elapsed:.0f}秒 | 剩余: {remaining_str}    "
    )
    sys.stdout.flush()


def print_summary(summary: Dict[str, Any]) -> None:
    """
    打印巡检摘要
    
    Args:
        summary: 摘要信息
    """
    print("\n" + "="*80)
    print("巡检完成摘要")
    print("="*80)
    
    print(f"\n【基本信息】")
    print(f"  总服务器数: {summary.get('total_servers', 0)}")
    print(f"  成功连接: {summary.get('connected', 0)}")
    print(f"  连接失败: {summary.get('not_connected', 0)}")
    print(f"  巡检耗时: {summary.get('elapsed_seconds', 0):.2f} 秒")
    
    print(f"\n【状态分布】")
    status_dist = summary.get('status_distribution', {})
    for status, count in status_dist.items():
        print(f"  {status}: {count} 台")
    
    print(f"\n【组件状态统计】")
    component_status = summary.get('component_status', {})
    component_names = {
        'power': '电源',
        'disk': '硬盘',
        'cpu': 'CPU',
        'memory': '内存',
        'fan': '风扇'
    }
    
    for comp_key, comp_name in component_names.items():
        comp_data = component_status.get(comp_key, {})
        if comp_data:
            normal = comp_data.get('正常', 0)
            warning = comp_data.get('警告', 0)
            error = comp_data.get('错误', 0) + comp_data.get('检查失败', 0)
            unknown = comp_data.get('未知', 0)
            
            print(f"  {comp_name}: 正常={normal}, 警告={warning}, 错误={error}, 未知={unknown}")
    
    print("\n" + "="*80)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='华为5280HF服务器集群巡检系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 使用配置文件运行
  python main.py --config config.yaml
  
  # 指定服务器列表文件
  python main.py --servers servers.txt
  
  # 手动指定服务器IP
  python main.py --ips 192.168.1.1 192.168.1.2 192.168.1.3
  
  # 指定用户名密码
  python main.py --servers servers.txt --username admin --password your_pass
  
  # 调整并发数
  python main.py --config config.yaml --workers 100
  
  # 启用详细日志
  python main.py --config config.yaml --log-level DEBUG
        '''
    )
    
    # 配置选项
    parser.add_argument('--config', '-c', type=str, default='',
                        help='配置文件路径（支持YAML/JSON格式）')
    
    # 服务器列表选项
    server_group = parser.add_mutually_exclusive_group()
    server_group.add_argument('--servers', '-s', type=str, default='',
                              help='服务器列表文件路径（支持txt/json/yaml格式）')
    server_group.add_argument('--ips', '-i', nargs='+', default=[],
                              help='手动指定服务器IP列表')
    
    # SSH连接选项
    parser.add_argument('--username', '-u', type=str, default='',
                        help='SSH用户名')
    parser.add_argument('--password', '-p', type=str, default='',
                        help='SSH密码')
    parser.add_argument('--port', type=int, default=0,
                        help='SSH端口')
    
    # 并发选项
    parser.add_argument('--workers', '-w', type=int, default=0,
                        help='并发线程数（默认50）')
    
    # 输出选项
    parser.add_argument('--output', '-o', type=str, default='',
                        help='输出目录（默认./reports）')
    
    # 日志选项
    parser.add_argument('--log-level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                        help='日志级别（默认INFO）')
    parser.add_argument('--log-file', type=str, default='',
                        help='日志文件路径')
    
    # 巡检选项
    parser.add_argument('--checks', nargs='+', default=[],
                        choices=['power', 'disk', 'cpu', 'memory', 'fan'],
                        help='指定要执行的检查项（默认全部执行）')
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logging(args.log_level, args.log_file)
    
    logger = logging.getLogger(__name__)
    logger.info("="*60)
    logger.info("华为5280HF服务器集群巡检系统启动")
    logger.info("="*60)
    logger.info(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 加载配置
    config_path = args.config or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'config', 'config.yaml'
    )
    config = load_config(config_path)
    
    # 命令行参数覆盖配置
    # SSH配置
    if args.username:
        config['ssh']['username'] = args.username
    if args.password:
        config['ssh']['password'] = args.password
    if args.port:
        config['ssh']['port'] = args.port
    
    # 并发配置
    if args.workers:
        config['concurrency']['max_workers'] = args.workers
        config['concurrency']['max_concurrent_connections'] = args.workers
    
    # 输出配置
    if args.output:
        config['output']['output_dir'] = args.output
    
    # 检查项配置
    if args.checks:
        config['inspection']['enabled_checks'] = args.checks
    
    # 准备服务器列表
    server_provider: Optional[ServerListProvider] = None
    
    if args.ips:
        # 手动指定IP
        logger.info(f"使用命令行指定的服务器IP: {len(args.ips)} 台")
        servers = [ServerInfo(ip=ip) for ip in args.ips]
    elif args.servers:
        # 从指定文件读取
        logger.info(f"从服务器列表文件读取: {args.servers}")
        from modules.server_list_provider import ConfigFileProvider
        server_provider = ConfigFileProvider(args.servers)
        servers = server_provider.get_servers()
    else:
        # 使用配置中的数据源
        logger.info("使用配置文件中的服务器列表数据源")
        server_provider = create_server_provider(config['server_list'])
        servers = server_provider.get_servers()
    
    if not servers:
        logger.error("未获取到任何服务器，请检查配置或服务器列表")
        sys.exit(1)
    
    logger.info(f"共获取到 {len(servers)} 台服务器")
    
    # 转换为并发巡检器需要的格式
    server_list = [
        {'ip': s.ip, 'name': s.name}
        for s in servers
    ]
    
    # 创建并发巡检器
    logger.info(f"并发线程数: {config['concurrency']['max_workers']}")
    inspector = ConcurrentInspector(
        max_workers=config['concurrency']['max_workers'],
        max_concurrent_connections=config['concurrency']['max_concurrent_connections'],
        progress_callback=progress_callback
    )
    
    # 执行巡检
    logger.info("开始执行服务器巡检...")
    print("\n" + "="*80)
    print(f"开始巡检 {len(servers)} 台服务器...")
    print("="*80 + "\n")
    
    start_time = datetime.now()
    
    try:
        results = inspector.run_inspection(
            servers=server_list,
            ssh_config=config['ssh'],
            inspection_config=config['inspection']
        )
    except KeyboardInterrupt:
        logger.warning("用户中断巡检")
        print("\n\n用户中断巡检，正在退出...")
        sys.exit(0)
    except Exception as e:
        logger.exception(f"巡检执行失败: {e}")
        print(f"\n巡检执行失败: {e}")
        sys.exit(1)
    
    end_time = datetime.now()
    print("\n")  # 换行
    
    # 获取摘要
    summary = inspector.get_summary(results)
    
    # 打印摘要
    print_summary(summary)
    
    # 生成报告
    output_dir = config['output'].get('output_dir', './reports')
    logger.info(f"正在生成巡检报告到: {output_dir}")
    
    try:
        generator = ExcelReportGenerator(output_dir=output_dir)
        report_path = generator.generate_report(results, summary)
        print(f"\n巡检报告已生成: {report_path}")
        logger.info(f"巡检报告已生成: {report_path}")
    except Exception as e:
        logger.exception(f"生成报告失败: {e}")
        print(f"\n生成报告失败: {e}")
    
    # 统计异常服务器
    error_servers = [r for r in results if r.overall_status in [CheckStatus.ERROR, CheckStatus.FAILED]]
    warning_servers = [r for r in results if r.overall_status == CheckStatus.WARNING]
    
    if error_servers:
        print(f"\n【异常服务器列表 ({len(error_servers)} 台)】")
        for r in error_servers:
            error_info = r.connect_error or "检测到硬件异常"
            print(f"  - {r.server_ip} ({r.server_name}): {r.overall_status.value} - {error_info}")
    
    if warning_servers:
        print(f"\n【警告服务器列表 ({len(warning_servers)} 台)】")
        for r in warning_servers:
            print(f"  - {r.server_ip} ({r.server_name}): {r.overall_status.value}")
    
    # 完成
    total_time = (end_time - start_time).total_seconds()
    logger.info(f"巡检完成，总耗时: {total_time:.2f} 秒")
    print(f"\n巡检完成，总耗时: {total_time:.2f} 秒")
    
    # 退出码
    if error_servers:
        sys.exit(2)  # 有错误
    elif warning_servers:
        sys.exit(1)  # 有警告
    else:
        sys.exit(0)  # 全部正常


if __name__ == '__main__':
    main()
