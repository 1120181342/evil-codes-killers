"""
SSH客户端模块 - 用于连接华为5280HF服务器并执行命令
"""

import paramiko
import socket
from typing import Optional, Tuple, Dict, Any
import logging
import time

logger = logging.getLogger(__name__)


class SSHClient:
    """SSH客户端封装类"""
    
    def __init__(self, 
                 host: str,
                 port: int = 22,
                 username: str = "root",
                 password: str = "",
                 timeout: int = 30,
                 max_retries: int = 3,
                 retry_delay: int = 5):
        """
        初始化SSH客户端
        
        Args:
            host: 服务器IP地址
            port: SSH端口
            username: 用户名
            password: 密码
            timeout: 连接超时时间(秒)
            max_retries: 最大重试次数
            retry_delay: 重试间隔(秒)
        """
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        self.client: Optional[paramiko.SSHClient] = None
        self.connected = False
        
    def connect(self) -> Tuple[bool, str]:
        """
        建立SSH连接
        
        Returns:
            Tuple[bool, str]: (是否成功, 错误信息)
        """
        attempt = 0
        last_error = ""
        
        while attempt < self.max_retries:
            try:
                if self.client:
                    try:
                        self.client.close()
                    except Exception:
                        pass
                
                self.client = paramiko.SSHClient()
                self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
                
                logger.debug(f"正在连接 {self.host}:{self.port} (尝试 {attempt + 1}/{self.max_retries})")
                
                self.client.connect(
                    hostname=self.host,
                    port=self.port,
                    username=self.username,
                    password=self.password,
                    timeout=self.timeout,
                    banner_timeout=self.timeout,
                    auth_timeout=self.timeout
                )
                
                self.connected = True
                logger.info(f"成功连接到 {self.host}")
                return True, ""
                
            except paramiko.AuthenticationException as e:
                last_error = f"认证失败: {str(e)}"
                logger.error(f"{self.host} 认证失败: {e}")
                break
                
            except socket.timeout as e:
                last_error = f"连接超时: {str(e)}"
                logger.warning(f"{self.host} 连接超时 (尝试 {attempt + 1}/{self.max_retries}): {e}")
                
            except socket.error as e:
                last_error = f"网络错误: {str(e)}"
                logger.warning(f"{self.host} 网络错误 (尝试 {attempt + 1}/{self.max_retries}): {e}")
                
            except paramiko.SSHException as e:
                last_error = f"SSH协议错误: {str(e)}"
                logger.warning(f"{self.host} SSH协议错误 (尝试 {attempt + 1}/{self.max_retries}): {e}")
                
            except Exception as e:
                last_error = f"未知错误: {str(e)}"
                logger.error(f"{self.host} 连接错误 (尝试 {attempt + 1}/{self.max_retries}): {e}")
            
            attempt += 1
            if attempt < self.max_retries:
                time.sleep(self.retry_delay)
        
        self.connected = False
        return False, last_error
    
    def execute_command(self, command: str, timeout: int = 10) -> Tuple[bool, str, str]:
        """
        执行命令
        
        Args:
            command: 要执行的命令
            timeout: 命令超时时间(秒)
            
        Returns:
            Tuple[bool, str, str]: (是否成功, 标准输出, 错误输出)
        """
        if not self.connected or not self.client:
            return False, "", "未建立连接"
        
        try:
            logger.debug(f"在 {self.host} 执行命令: {command}")
            
            stdin, stdout, stderr = self.client.exec_command(command, timeout=timeout)
            
            stdout_data = stdout.read().decode('utf-8', errors='ignore')
            stderr_data = stderr.read().decode('utf-8', errors='ignore')
            exit_code = stdout.channel.recv_exit_status()
            
            if exit_code == 0:
                return True, stdout_data, stderr_data
            else:
                return False, stdout_data, f"命令执行失败，退出码: {exit_code}, 错误: {stderr_data}"
                
        except socket.timeout:
            error_msg = f"命令执行超时 ({timeout}秒)"
            logger.error(f"{self.host} {error_msg}: {command}")
            return False, "", error_msg
            
        except Exception as e:
            error_msg = f"命令执行异常: {str(e)}"
            logger.error(f"{self.host} {error_msg}: {command}")
            return False, "", error_msg
    
    def disconnect(self):
        """断开SSH连接"""
        try:
            if self.client:
                self.client.close()
                logger.debug(f"已断开与 {self.host} 的连接")
        except Exception as e:
            logger.warning(f"断开连接时出错: {e}")
        finally:
            self.connected = False
            self.client = None
    
    def __enter__(self):
        """上下文管理器入口"""
        success, error = self.connect()
        if not success:
            raise ConnectionError(f"无法连接到 {self.host}: {error}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.disconnect()
        return False
