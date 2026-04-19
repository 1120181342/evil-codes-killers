"""
IP地址验证模块 - 用于识别异常IPv4地址
"""

import logging
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class IPValidationResult:
    """IP地址验证结果"""
    ip_address: str
    line_number: int = 0
    is_valid_format: bool = True
    is_abnormal: bool = False
    format_error: str = ""
    abnormal_reason: str = ""
    octets: List[int] = field(default_factory=list)
    abnormal_octets: List[Tuple[int, int]] = field(default_factory=list)
    
    @property
    def has_issues(self) -> bool:
        """检查是否有问题（格式错误或异常）"""
        return not self.is_valid_format or self.is_abnormal


class IPAddressValidator:
    """IP地址验证器"""
    
    # IPv4地址的正则表达式（宽松匹配，用于提取结构）
    LOOSE_IP_PATTERN = re.compile(r'^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$')
    
    # 正常IPv4地址的每个八位组范围
    MIN_OCTET = 0
    MAX_OCTET = 255
    
    def __init__(self):
        """初始化IP验证器"""
        pass
    
    def validate_ip(self, ip_address: str, line_number: int = 0) -> IPValidationResult:
        """
        验证单个IP地址
        
        Args:
            ip_address: IP地址字符串
            line_number: 在文件中的行号（用于报告）
            
        Returns:
            IPValidationResult: 验证结果
        """
        result = IPValidationResult(
            ip_address=ip_address.strip(),
            line_number=line_number
        )
        
        # 去除前后空白
        cleaned_ip = ip_address.strip()
        
        # 检查是否为空
        if not cleaned_ip:
            result.is_valid_format = False
            result.format_error = "IP地址为空"
            return result
        
        # 匹配IP地址格式
        match = self.LOOSE_IP_PATTERN.match(cleaned_ip)
        if not match:
            result.is_valid_format = False
            result.format_error = f"IP地址格式错误: {cleaned_ip}"
            return result
        
        # 提取四个八位组
        try:
            octets = [int(match.group(1)), int(match.group(2)), 
                      int(match.group(3)), int(match.group(4))]
            result.octets = octets
        except ValueError as e:
            result.is_valid_format = False
            result.format_error = f"IP地址解析错误: {str(e)}"
            return result
        
        # 检查每个八位组是否超过255（异常检测）
        abnormal_octets = []
        for idx, octet in enumerate(octets, start=1):
            if octet > self.MAX_OCTET:
                abnormal_octets.append((idx, octet))
        
        if abnormal_octets:
            result.is_abnormal = True
            result.abnormal_octets = abnormal_octets
            reasons = [f"第{idx}个八位组({octet})超过255" for idx, octet in abnormal_octets]
            result.abnormal_reason = "; ".join(reasons)
        
        # 同时检查是否小于0（虽然正则已经限制为\d，但转换后可能有问题）
        for idx, octet in enumerate(octets, start=1):
            if octet < self.MIN_OCTET:
                result.is_abnormal = True
                result.abnormal_octets.append((idx, octet))
                if result.abnormal_reason:
                    result.abnormal_reason += "; "
                result.abnormal_reason += f"第{idx}个八位组({octet})小于0"
        
        return result
    
    def validate_file(self, file_path: str) -> List[IPValidationResult]:
        """
        验证文件中的所有IP地址
        
        Args:
            file_path: 包含IP地址的文本文件路径
            
        Returns:
            List[IPValidationResult]: 所有IP地址的验证结果列表
        """
        results = []
        
        try:
            logger.info(f"开始读取IP地址文件: {file_path}")
            
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            total_lines = len(lines)
            logger.info(f"文件包含 {total_lines} 行")
            
            for line_num, line in enumerate(lines, start=1):
                # 跳过空行和纯空白行
                stripped_line = line.strip()
                if not stripped_line:
                    continue
                
                # 跳过注释行（如果有）
                if stripped_line.startswith('#') or stripped_line.startswith('//'):
                    continue
                
                # 验证IP地址
                validation_result = self.validate_ip(stripped_line, line_num)
                results.append(validation_result)
                
                if validation_result.has_issues:
                    if not validation_result.is_valid_format:
                        logger.warning(f"第{line_num}行 - 格式错误: {validation_result.format_error}")
                    if validation_result.is_abnormal:
                        logger.warning(f"第{line_num}行 - 异常IP: {validation_result.ip_address}, 原因: {validation_result.abnormal_reason}")
            
            logger.info(f"IP地址验证完成，共验证 {len(results)} 个IP地址")
            
        except FileNotFoundError:
            logger.error(f"文件未找到: {file_path}")
            raise
        except Exception as e:
            logger.error(f"读取文件时发生错误: {str(e)}")
            raise
        
        return results
    
    def get_abnormal_ips(self, results: List[IPValidationResult]) -> List[IPValidationResult]:
        """
        从验证结果中筛选出异常IP
        
        Args:
            results: 验证结果列表
            
        Returns:
            List[IPValidationResult]: 异常IP列表
        """
        return [r for r in results if r.is_abnormal]
    
    def get_format_errors(self, results: List[IPValidationResult]) -> List[IPValidationResult]:
        """
        从验证结果中筛选出格式错误的IP
        
        Args:
            results: 验证结果列表
            
        Returns:
            List[IPValidationResult]: 格式错误的IP列表
        """
        return [r for r in results if not r.is_valid_format]
    
    def get_statistics(self, results: List[IPValidationResult]) -> Dict[str, Any]:
        """
        获取验证统计信息
        
        Args:
            results: 验证结果列表
            
        Returns:
            Dict[str, Any]: 统计信息
        """
        total = len(results)
        abnormal_count = sum(1 for r in results if r.is_abnormal)
        format_error_count = sum(1 for r in results if not r.is_valid_format)
        valid_count = total - format_error_count
        normal_count = sum(1 for r in results if r.is_valid_format and not r.is_abnormal)
        
        # 统计异常八位组的分布
        octet_abnormal_counts = {1: 0, 2: 0, 3: 0, 4: 0}
        for result in results:
            for idx, _ in result.abnormal_octets:
                if idx in octet_abnormal_counts:
                    octet_abnormal_counts[idx] += 1
        
        return {
            'total_ips': total,
            'valid_format_count': valid_count,
            'format_error_count': format_error_count,
            'normal_count': normal_count,
            'abnormal_count': abnormal_count,
            'abnormal_percentage': (abnormal_count / total * 100) if total > 0 else 0,
            'octet_abnormal_distribution': octet_abnormal_counts,
            'validation_time': datetime.now().isoformat()
        }
