"""
并发处理模块 - 高效处理大量服务器巡检
"""

import logging
import time
from typing import List, Dict, Any, Optional, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock, Semaphore
from queue import Queue

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.ssh_client import SSHClient
from modules.hardware_checker import (
    PowerChecker, DiskChecker, CPUChecker, 
    MemoryChecker, FanChecker, CheckResult, CheckStatus
)

logger = logging.getLogger(__name__)


@dataclass
class ServerInspectionResult:
    """单台服务器巡检结果"""
    server_ip: str
    server_name: str = ""
    inspection_time: datetime = field(default_factory=datetime.now)
    
    connect_status: bool = False
    connect_error: str = ""
    
    power_status: CheckStatus = CheckStatus.UNKNOWN
    power_details: Dict[str, Any] = field(default_factory=dict)
    power_error: str = ""
    
    disk_status: CheckStatus = CheckStatus.UNKNOWN
    disk_details: Dict[str, Any] = field(default_factory=dict)
    disk_error: str = ""
    
    cpu_status: CheckStatus = CheckStatus.UNKNOWN
    cpu_details: Dict[str, Any] = field(default_factory=dict)
    cpu_error: str = ""
    
    memory_status: CheckStatus = CheckStatus.UNKNOWN
    memory_details: Dict[str, Any] = field(default_factory=dict)
    memory_error: str = ""
    
    fan_status: CheckStatus = CheckStatus.UNKNOWN
    fan_details: Dict[str, Any] = field(default_factory=dict)
    fan_error: str = ""
    
    overall_status: CheckStatus = CheckStatus.UNKNOWN
    raw_output: str = ""
    
    @property
    def is_successful(self) -> bool:
        """检查是否连接成功"""
        return self.connect_status
    
    @property
    def has_errors(self) -> bool:
        """检查是否有错误状态"""
        statuses = [
            self.power_status,
            self.disk_status,
            self.cpu_status,
            self.memory_status,
            self.fan_status
        ]
        return any(s in [CheckStatus.ERROR, CheckStatus.FAILED] for s in statuses)
    
    @property
    def has_warnings(self) -> bool:
        """检查是否有警告状态"""
        statuses = [
            self.power_status,
            self.disk_status,
            self.cpu_status,
            self.memory_status,
            self.fan_status
        ]
        return any(s == CheckStatus.WARNING for s in statuses)
    
    def calculate_overall_status(self):
        """计算整体状态"""
        if not self.connect_status:
            self.overall_status = CheckStatus.FAILED
            return
        
        statuses = [
            self.power_status,
            self.disk_status,
            self.cpu_status,
            self.memory_status,
            self.fan_status
        ]
        
        if CheckStatus.ERROR in statuses or CheckStatus.FAILED in statuses:
            self.overall_status = CheckStatus.ERROR
        elif CheckStatus.WARNING in statuses:
            self.overall_status = CheckStatus.WARNING
        elif CheckStatus.UNKNOWN in statuses:
            self.overall_status = CheckStatus.UNKNOWN
        elif all(s == CheckStatus.NORMAL for s in statuses):
            self.overall_status = CheckStatus.NORMAL
        else:
            self.overall_status = CheckStatus.UNKNOWN


@dataclass
class InspectionProgress:
    """巡检进度跟踪"""
    total_servers: int = 0
    completed_servers: int = 0
    failed_servers: int = 0
    success_servers: int = 0
    
    current_running: int = 0
    
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    
    def __post_init__(self):
        self._lock = Lock()
    
    @property
    def elapsed_seconds(self) -> float:
        """已用时间（秒）"""
        if self.start_time is None:
            return 0
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()
    
    @property
    def progress_percent(self) -> float:
        """进度百分比"""
        if self.total_servers == 0:
            return 0.0
        return (self.completed_servers / self.total_servers) * 100
    
    @property
    def estimated_remaining_seconds(self) -> Optional[float]:
        """估计剩余时间（秒）"""
        if self.completed_servers == 0:
            return None
        rate = self.completed_servers / self.elapsed_seconds if self.elapsed_seconds > 0 else 0
        if rate == 0:
            return None
        remaining = self.total_servers - self.completed_servers
        return remaining / rate
    
    def increment_completed(self, success: bool = True):
        """增加完成计数"""
        with self._lock:
            self.completed_servers += 1
            self.current_running -= 1
            if success:
                self.success_servers += 1
            else:
                self.failed_servers += 1
    
    def increment_running(self):
        """增加运行中计数"""
        with self._lock:
            self.current_running += 1


class ServerInspector:
    """服务器巡检执行器"""
    
    def __init__(self,
                 ssh_config: Dict[str, Any],
                 inspection_config: Dict[str, Any],
                 progress_callback: Optional[Callable] = None):
        """
        初始化巡检器
        
        Args:
            ssh_config: SSH连接配置
            inspection_config: 巡检配置
            progress_callback: 进度回调函数
        """
        self.ssh_config = ssh_config
        self.inspection_config = inspection_config
        self.progress_callback = progress_callback
        
        self.enabled_checks = inspection_config.get('enabled_checks', [
            'power', 'disk', 'cpu', 'memory', 'fan'
        ])
        self.timeout_per_check = inspection_config.get('timeout_per_check', 10)
        
    def inspect_single_server(self, server_ip: str, server_name: str = "") -> ServerInspectionResult:
        """
        巡检单台服务器
        
        Args:
            server_ip: 服务器IP地址
            server_name: 服务器名称
            
        Returns:
            ServerInspectionResult: 巡检结果
        """
        result = ServerInspectionResult(
            server_ip=server_ip,
            server_name=server_name or server_ip
        )
        
        try:
            # 创建SSH客户端
            ssh = SSHClient(
                host=server_ip,
                port=self.ssh_config.get('port', 22),
                username=self.ssh_config.get('username', 'root'),
                password=self.ssh_config.get('password', ''),
                timeout=self.ssh_config.get('timeout', 30),
                max_retries=self.ssh_config.get('max_retries', 3),
                retry_delay=self.ssh_config.get('retry_delay', 5)
            )
            
            # 尝试连接
            connect_success, connect_error = ssh.connect()
            result.connect_status = connect_success
            result.connect_error = connect_error
            
            if not connect_success:
                logger.error(f"无法连接到服务器 {server_ip}: {connect_error}")
                result.calculate_overall_status()
                return result
            
            try:
                # 电源检查
                if 'power' in self.enabled_checks:
                    logger.info(f"正在检查 {server_ip} 的电源状态...")
                    power_checker = PowerChecker(ssh, timeout=self.timeout_per_check)
                    power_result = power_checker.check()
                    result.power_status = power_result.status
                    result.power_details = power_result.details
                    result.power_error = power_result.error_message
                    result.raw_output += f"=== 电源检查 ===\n{power_result.raw_output}\n\n"
                
                # 硬盘检查
                if 'disk' in self.enabled_checks:
                    logger.info(f"正在检查 {server_ip} 的硬盘状态...")
                    disk_checker = DiskChecker(ssh, timeout=self.timeout_per_check * 2)
                    disk_result = disk_checker.check()
                    result.disk_status = disk_result.status
                    result.disk_details = disk_result.details
                    result.disk_error = disk_result.error_message
                    result.raw_output += f"=== 硬盘检查 ===\n{disk_result.raw_output}\n\n"
                
                # CPU检查
                if 'cpu' in self.enabled_checks:
                    logger.info(f"正在检查 {server_ip} 的CPU状态...")
                    cpu_checker = CPUChecker(ssh, timeout=self.timeout_per_check)
                    cpu_result = cpu_checker.check()
                    result.cpu_status = cpu_result.status
                    result.cpu_details = cpu_result.details
                    result.cpu_error = cpu_result.error_message
                    result.raw_output += f"=== CPU检查 ===\n{cpu_result.raw_output}\n\n"
                
                # 内存检查
                if 'memory' in self.enabled_checks:
                    logger.info(f"正在检查 {server_ip} 的内存状态...")
                    memory_checker = MemoryChecker(ssh, timeout=self.timeout_per_check)
                    memory_result = memory_checker.check()
                    result.memory_status = memory_result.status
                    result.memory_details = memory_result.details
                    result.memory_error = memory_result.error_message
                    result.raw_output += f"=== 内存检查 ===\n{memory_result.raw_output}\n\n"
                
                # 风扇检查
                if 'fan' in self.enabled_checks:
                    logger.info(f"正在检查 {server_ip} 的风扇状态...")
                    fan_checker = FanChecker(ssh, timeout=self.timeout_per_check)
                    fan_result = fan_checker.check()
                    result.fan_status = fan_result.status
                    result.fan_details = fan_result.details
                    result.fan_error = fan_result.error_message
                    result.raw_output += f"=== 风扇检查 ===\n{fan_result.raw_output}\n\n"
                
            finally:
                # 断开连接
                ssh.disconnect()
            
            # 计算整体状态
            result.calculate_overall_status()
            
            logger.info(f"服务器 {server_ip} 巡检完成，整体状态: {result.overall_status.value}")
            
        except Exception as e:
            logger.exception(f"巡检服务器 {server_ip} 时发生异常: {e}")
            result.connect_status = False
            result.connect_error = str(e)
            result.calculate_overall_status()
        
        return result


class ConcurrentInspector:
    """并发巡检器 - 处理大量服务器"""
    
    def __init__(self,
                 max_workers: int = 50,
                 max_concurrent_connections: int = 50,
                 progress_callback: Optional[Callable] = None):
        """
        初始化并发巡检器
        
        Args:
            max_workers: 最大线程数
            max_concurrent_connections: 最大并发连接数
            progress_callback: 进度回调函数
        """
        self.max_workers = max_workers
        self.max_concurrent_connections = max_concurrent_connections
        self.progress_callback = progress_callback
        
        # 连接信号量，控制并发连接数
        self.connection_semaphore = Semaphore(max_concurrent_connections)
        
        self.progress = InspectionProgress()
        
    def run_inspection(self,
                       servers: List[Dict[str, str]],
                       ssh_config: Dict[str, Any],
                       inspection_config: Dict[str, Any]) -> List[ServerInspectionResult]:
        """
        执行并发巡检
        
        Args:
            servers: 服务器列表，每个元素包含 'ip' 和可选的 'name'
            ssh_config: SSH配置
            inspection_config: 巡检配置
            
        Returns:
            List[ServerInspectionResult]: 所有服务器的巡检结果
        """
        results: List[ServerInspectionResult] = []
        
        # 初始化进度
        self.progress.total_servers = len(servers)
        self.progress.start_time = datetime.now()
        self.progress.completed_servers = 0
        self.progress.failed_servers = 0
        self.progress.success_servers = 0
        self.progress.current_running = 0
        
        logger.info(f"开始并发巡检，共 {len(servers)} 台服务器，并发数: {self.max_workers}")
        
        # 创建巡检器
        inspector = ServerInspector(
            ssh_config=ssh_config,
            inspection_config=inspection_config,
            progress_callback=self.progress_callback
        )
        
        # 定义包装函数，处理信号量和进度
        def inspect_with_semaphore(server: Dict[str, str]) -> ServerInspectionResult:
            server_ip = server.get('ip', '')
            server_name = server.get('name', server_ip)
            
            self.progress.increment_running()
            
            if self.progress_callback:
                self.progress_callback(self.progress)
            
            try:
                with self.connection_semaphore:
                    result = inspector.inspect_single_server(server_ip, server_name)
            finally:
                self.progress.increment_completed(success=result.is_successful)
                
                if self.progress_callback:
                    self.progress_callback(self.progress)
            
            return result
        
        # 使用线程池执行
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有任务
            future_to_server = {
                executor.submit(inspect_with_semaphore, server): server
                for server in servers
            }
            
            # 收集结果
            for future in as_completed(future_to_server):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    server = future_to_server[future]
                    server_ip = server.get('ip', 'unknown')
                    logger.error(f"巡检服务器 {server_ip} 时发生线程异常: {e}")
                    
                    # 创建失败的结果
                    failed_result = ServerInspectionResult(
                        server_ip=server_ip,
                        server_name=server.get('name', server_ip)
                    )
                    failed_result.connect_status = False
                    failed_result.connect_error = f"线程执行异常: {str(e)}"
                    failed_result.calculate_overall_status()
                    results.append(failed_result)
        
        self.progress.end_time = datetime.now()
        
        logger.info(
            f"巡检完成！总服务器: {self.progress.total_servers}, "
            f"成功: {self.progress.success_servers}, "
            f"失败: {self.progress.failed_servers}, "
            f"耗时: {self.progress.elapsed_seconds:.2f}秒"
        )
        
        return results
    
    def get_summary(self, results: List[ServerInspectionResult]) -> Dict[str, Any]:
        """
        获取巡检结果摘要
        
        Args:
            results: 巡检结果列表
            
        Returns:
            Dict[str, Any]: 摘要信息
        """
        total = len(results)
        connected = sum(1 for r in results if r.connect_status)
        not_connected = total - connected
        
        # 按整体状态统计
        status_counts = {
            CheckStatus.NORMAL: 0,
            CheckStatus.WARNING: 0,
            CheckStatus.ERROR: 0,
            CheckStatus.FAILED: 0,
            CheckStatus.UNKNOWN: 0
        }
        
        # 按各组件状态统计
        component_status = {
            'power': {s: 0 for s in CheckStatus},
            'disk': {s: 0 for s in CheckStatus},
            'cpu': {s: 0 for s in CheckStatus},
            'memory': {s: 0 for s in CheckStatus},
            'fan': {s: 0 for s in CheckStatus}
        }
        
        for result in results:
            status_counts[result.overall_status] += 1
            
            if result.connect_status:
                component_status['power'][result.power_status] += 1
                component_status['disk'][result.disk_status] += 1
                component_status['cpu'][result.cpu_status] += 1
                component_status['memory'][result.memory_status] += 1
                component_status['fan'][result.fan_status] += 1
        
        return {
            'total_servers': total,
            'connected': connected,
            'not_connected': not_connected,
            'status_distribution': {
                s.value: count for s, count in status_counts.items() if count > 0
            },
            'component_status': {
                component: {
                    s.value: count for s, count in counts.items() if count > 0
                }
                for component, counts in component_status.items()
            },
            'start_time': self.progress.start_time.isoformat() if self.progress.start_time else None,
            'end_time': self.progress.end_time.isoformat() if self.progress.end_time else None,
            'elapsed_seconds': self.progress.elapsed_seconds
        }
