#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
异常IP地址检测脚本
用于识别包含异常八位组（>255）的IPv4地址
"""

import os
import sys
import argparse
import logging
from datetime import datetime
from typing import Dict, Any, Optional, List

# 添加模块路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.ip_validator import IPAddressValidator, IPValidationResult
from modules.ip_report_generator import IPReportGenerator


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


def print_statistics(statistics: Dict[str, Any], 
                    abnormal_results: List[IPValidationResult],
                    format_errors: List[IPValidationResult]) -> None:
    """
    打印检测统计信息
    
    Args:
        statistics: 统计信息
        abnormal_results: 异常IP列表
        format_errors: 格式错误列表
    """
    print("\n" + "="*80)
    print("异常IP地址检测完成摘要")
    print("="*80)
    
    print(f"\n【基本信息】")
    print(f"  总IP数量: {statistics.get('total_ips', 0)}")
    print(f"  有效格式数量: {statistics.get('valid_format_count', 0)}")
    print(f"  格式错误数量: {statistics.get('format_error_count', 0)}")
    print(f"  正常IP数量: {statistics.get('normal_count', 0)}")
    print(f"  异常IP数量: {statistics.get('abnormal_count', 0)}")
    print(f"  异常比例: {statistics.get('abnormal_percentage', 0):.2f}%")
    
    # 异常八位组分布
    octet_dist = statistics.get('octet_abnormal_distribution', {})
    if octet_dist and any(octet_dist.values()):
        print(f"\n【异常八位组分布】")
        for idx in range(1, 5):
            count = octet_dist.get(idx, 0)
            print(f"  第{idx}位: {count} 次")
    
    # 异常IP列表
    if abnormal_results:
        print(f"\n【异常IP地址列表 ({len(abnormal_results)} 个)】")
        for result in abnormal_results:
            octet_str = ", ".join([f"第{idx}位({octet})" for idx, octet in result.abnormal_octets])
            print(f"  行{result.line_number}: {result.ip_address} - 异常: {octet_str}")
    
    # 格式错误列表
    if format_errors:
        print(f"\n【格式错误列表 ({len(format_errors)} 个)】")
        for result in format_errors:
            print(f"  行{result.line_number}: '{result.ip_address}' - {result.format_error}")
    
    print("\n" + "="*80)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='异常IP地址检测工具 - 识别包含异常八位组(>255)的IPv4地址',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 检测指定文件中的IP地址
  python ip_inspector.py --input ips.txt
  
  # 指定输出目录
  python ip_inspector.py --input ips.txt --output ./output
  
  # 启用详细日志
  python ip_inspector.py --input ips.txt --log-level DEBUG
  
  # 保存日志到文件
  python ip_inspector.py --input ips.txt --log-file detection.log
  
检测规则说明:
  IPv4地址由4个8位二进制数组成，每个数的十进制范围应为0-255。
  本脚本会检测并输出任何包含八位组大于255的异常IP地址。
  
  例如:
    - 192.168.1.256 (异常: 第4位256>255)
    - 10.0.300.1 (异常: 第3位300>255)
    - 256.256.256.256 (异常: 所有位都>255)
        '''
    )
    
    # 输入输出选项
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='包含IP地址的输入文件路径（必需）')
    parser.add_argument('--output', '-o', type=str, default='./reports',
                        help='输出目录（默认: ./reports）')
    
    # 日志选项
    parser.add_argument('--log-level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                        help='日志级别（默认: INFO）')
    parser.add_argument('--log-file', type=str, default='',
                        help='日志文件路径（可选）')
    
    # 报告选项
    parser.add_argument('--no-excel', action='store_true',
                        help='不生成Excel报告，只在控制台输出结果')
    parser.add_argument('--filename-prefix', type=str, default='异常IP检测',
                        help='Excel文件名前缀（默认: 异常IP检测）')
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logging(args.log_level, args.log_file)
    
    logger = logging.getLogger(__name__)
    logger.info("="*60)
    logger.info("异常IP地址检测工具启动")
    logger.info("="*60)
    logger.info(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"输入文件: {args.input}")
    logger.info(f"输出目录: {args.output}")
    
    # 验证输入文件
    if not os.path.exists(args.input):
        logger.error(f"输入文件不存在: {args.input}")
        print(f"错误: 输入文件不存在: {args.input}")
        sys.exit(1)
    
    # 创建验证器并执行检测
    logger.info("开始检测IP地址...")
    print("\n" + "="*80)
    print(f"开始检测文件: {args.input}")
    print("="*80 + "\n")
    
    start_time = datetime.now()
    
    try:
        validator = IPAddressValidator()
        
        # 验证文件中的所有IP
        validation_results = validator.validate_file(args.input)
        
        if not validation_results:
            logger.warning("未在文件中找到任何有效IP地址")
            print("\n警告: 未在文件中找到任何有效IP地址")
            sys.exit(0)
        
        # 获取统计信息
        statistics = validator.get_statistics(validation_results)
        
        # 获取异常IP和格式错误
        abnormal_results = validator.get_abnormal_ips(validation_results)
        format_errors = validator.get_format_errors(validation_results)
        
        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()
        
        # 打印统计信息
        print_statistics(statistics, abnormal_results, format_errors)
        
        # 生成Excel报告
        if not args.no_excel:
            logger.info(f"正在生成Excel报告到: {args.output}")
            
            try:
                generator = IPReportGenerator(output_dir=args.output)
                
                # 生成文件名（时间-记录格式）
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{timestamp}-{args.filename_prefix}.xlsx"
                
                report_path = generator.generate_report(
                    validation_results=validation_results,
                    statistics=statistics,
                    filename=filename
                )
                
                print(f"\nExcel报告已生成: {report_path}")
                logger.info(f"Excel报告已生成: {report_path}")
                
            except Exception as e:
                logger.exception(f"生成Excel报告失败: {e}")
                print(f"\n生成Excel报告失败: {e}")
        
        # 完成
        logger.info(f"检测完成，总耗时: {total_time:.2f} 秒")
        print(f"\n检测完成，总耗时: {total_time:.2f} 秒")
        
        # 退出码
        if abnormal_results:
            sys.exit(2)  # 有异常IP
        elif format_errors:
            sys.exit(1)  # 有格式错误
        else:
            sys.exit(0)  # 全部正常
        
    except KeyboardInterrupt:
        logger.warning("用户中断检测")
        print("\n\n用户中断检测，正在退出...")
        sys.exit(0)
    except Exception as e:
        logger.exception(f"检测执行失败: {e}")
        print(f"\n检测执行失败: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
