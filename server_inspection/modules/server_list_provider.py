"""
服务器列表获取模块 - 支持多种获取方式
"""

import logging
import json
import os
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from datetime import datetime, timedelta

import requests

logger = logging.getLogger(__name__)


@dataclass
class ServerInfo:
    """服务器信息"""
    ip: str
    name: str = ""
    description: str = ""
    tags: List[str] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.tags is None:
            self.tags = []
        if self.metadata is None:
            self.metadata = {}
        if not self.name:
            self.name = self.ip


class ServerListProvider(ABC):
    """服务器列表提供者基类"""
    
    @abstractmethod
    def get_servers(self) -> List[ServerInfo]:
        """
        获取服务器列表
        
        Returns:
            List[ServerInfo]: 服务器信息列表
        """
        pass


class ConfigFileProvider(ServerListProvider):
    """从配置文件读取服务器列表"""
    
    def __init__(self, config_path: str):
        """
        初始化
        
        Args:
            config_path: 配置文件路径（支持 .txt, .json, .yaml/.yml）
        """
        self.config_path = config_path
        
    def get_servers(self) -> List[ServerInfo]:
        """
        从配置文件读取服务器列表
        
        支持的格式：
        1. .txt: 每行一个IP，可选格式: ip|name
        2. .json: JSON数组格式
        3. .yaml/.yml: YAML格式
        """
        if not os.path.exists(self.config_path):
            logger.error(f"配置文件不存在: {self.config_path}")
            return []
        
        ext = os.path.splitext(self.config_path)[1].lower()
        
        try:
            if ext == '.txt':
                return self._parse_txt()
            elif ext == '.json':
                return self._parse_json()
            elif ext in ['.yaml', '.yml']:
                return self._parse_yaml()
            else:
                # 默认尝试按txt解析
                logger.warning(f"不支持的文件格式 {ext}，尝试按txt解析")
                return self._parse_txt()
                
        except Exception as e:
            logger.exception(f"读取服务器列表失败: {e}")
            return []
    
    def _parse_txt(self) -> List[ServerInfo]:
        """解析txt格式"""
        servers = []
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                
                # 跳过空行和注释
                if not line or line.startswith('#') or line.startswith('//'):
                    continue
                
                # 支持格式: ip 或 ip|name 或 ip,name
                parts = line.replace('|', ',').split(',')
                
                if len(parts) >= 1:
                    ip = parts[0].strip()
                    name = parts[1].strip() if len(parts) >= 2 else ""
                    
                    if ip:
                        servers.append(ServerInfo(ip=ip, name=name))
        
        logger.info(f"从txt文件读取了 {len(servers)} 台服务器")
        return servers
    
    def _parse_json(self) -> List[ServerInfo]:
        """解析json格式"""
        servers = []
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    ip = item.get('ip', '') or item.get('host', '')
                    if ip:
                        servers.append(ServerInfo(
                            ip=ip,
                            name=item.get('name', ''),
                            description=item.get('description', ''),
                            tags=item.get('tags', []),
                            metadata=item
                        ))
                elif isinstance(item, str):
                    # 简单的字符串IP列表
                    servers.append(ServerInfo(ip=item))
        
        logger.info(f"从json文件读取了 {len(servers)} 台服务器")
        return servers
    
    def _parse_yaml(self) -> List[ServerInfo]:
        """解析yaml格式"""
        try:
            import yaml
        except ImportError:
            logger.error("需要安装PyYAML来解析YAML文件: pip install pyyaml")
            return []
        
        servers = []
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    ip = item.get('ip', '') or item.get('host', '')
                    if ip:
                        servers.append(ServerInfo(
                            ip=ip,
                            name=item.get('name', ''),
                            description=item.get('description', ''),
                            tags=item.get('tags', []),
                            metadata=item
                        ))
                elif isinstance(item, str):
                    servers.append(ServerInfo(ip=item))
        
        logger.info(f"从yaml文件读取了 {len(servers)} 台服务器")
        return servers


class CMDBProvider(ServerListProvider):
    """从CMDB/API动态获取服务器列表"""
    
    def __init__(self,
                 api_url: str,
                 api_key: str = "",
                 timeout: int = 60,
                 cache_enabled: bool = True,
                 cache_ttl: int = 3600):
        """
        初始化
        
        Args:
            api_url: API接口地址
            api_key: API密钥
            timeout: 请求超时时间
            cache_enabled: 是否启用缓存
            cache_ttl: 缓存有效期（秒）
        """
        self.api_url = api_url
        self.api_key = api_key
        self.timeout = timeout
        self.cache_enabled = cache_enabled
        self.cache_ttl = cache_ttl
        
        self._cache: Optional[List[ServerInfo]] = None
        self._cache_time: Optional[datetime] = None
        
    def _is_cache_valid(self) -> bool:
        """检查缓存是否有效"""
        if not self.cache_enabled or self._cache is None or self._cache_time is None:
            return False
        return datetime.now() - self._cache_time < timedelta(seconds=self.cache_ttl)
    
    def get_servers(self) -> List[ServerInfo]:
        """
        从API获取服务器列表
        
        预期的API响应格式：
        {
            "code": 0,
            "message": "success",
            "data": [
                {"ip": "192.168.1.1", "name": "server01", ...},
                ...
            ]
        }
        或简单数组格式：
        [
            {"ip": "192.168.1.1", "name": "server01"},
            ...
        ]
        """
        # 检查缓存
        if self._is_cache_valid():
            logger.info("使用缓存的服务器列表")
            return self._cache
        
        servers = []
        
        try:
            headers = {
                'Content-Type': 'application/json',
                'User-Agent': 'Server-Inspection-Tool/1.0'
            }
            
            if self.api_key:
                headers['Authorization'] = f'Bearer {self.api_key}'
                headers['X-API-Key'] = self.api_key
            
            logger.info(f"正在从API获取服务器列表: {self.api_url}")
            
            response = requests.get(
                self.api_url,
                headers=headers,
                timeout=self.timeout,
                verify=False  # 跳过SSL验证，适用于内部系统
            )
            
            response.raise_for_status()
            
            try:
                data = response.json()
            except json.JSONDecodeError as e:
                logger.error(f"API响应不是有效的JSON: {e}")
                logger.debug(f"响应内容: {response.text[:500]}")
                return []
            
            # 解析响应
            servers = self._parse_api_response(data)
            
            # 更新缓存
            if self.cache_enabled:
                self._cache = servers
                self._cache_time = datetime.now()
            
            logger.info(f"从API获取了 {len(servers)} 台服务器")
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API请求失败: {e}")
            
            # 尝试使用过期缓存
            if self._cache is not None:
                logger.warning("使用过期的缓存数据")
                return self._cache
        
        return servers
    
    def _parse_api_response(self, data) -> List[ServerInfo]:
        """解析API响应"""
        servers = []
        
        # 处理标准响应格式 {code, message, data}
        if isinstance(data, dict):
            # 尝试提取data字段
            server_list = data.get('data', data.get('result', data.get('list', data)))
            
            if isinstance(server_list, list):
                items = server_list
            else:
                # 如果data不是列表，检查整个响应是否是列表
                items = [data]
        elif isinstance(data, list):
            items = data
        else:
            logger.warning(f"无法解析API响应格式: {type(data)}")
            return []
        
        for item in items:
            if isinstance(item, dict):
                # 尝试提取IP和名称
                ip = (item.get('ip') or 
                      item.get('host') or 
                      item.get('server_ip') or 
                      item.get('ip_address') or '')
                
                if not ip:
                    # 尝试从其他字段提取
                    for key in item:
                        key_lower = key.lower()
                        if 'ip' in key_lower:
                            ip = item[key]
                            break
                
                if ip:
                    name = (item.get('name') or 
                           item.get('server_name') or 
                           item.get('hostname') or
                           item.get('display_name') or '')
                    
                    servers.append(ServerInfo(
                        ip=str(ip),
                        name=str(name) if name else "",
                        description=item.get('description', ''),
                        tags=item.get('tags', []),
                        metadata=item
                    ))
            elif isinstance(item, str):
                # 简单的IP字符串
                servers.append(ServerInfo(ip=item))
        
        return servers


class MultiSourceProvider(ServerListProvider):
    """多源服务器列表提供者"""
    
    def __init__(self, providers: List[ServerListProvider]):
        """
        初始化
        
        Args:
            providers: 提供者列表
        """
        self.providers = providers
    
    def get_servers(self) -> List[ServerInfo]:
        """从所有源获取服务器列表并合并"""
        all_servers = []
        seen_ips = set()
        
        for provider in self.providers:
            try:
                servers = provider.get_servers()
                for server in servers:
                    if server.ip not in seen_ips:
                        seen_ips.add(server.ip)
                        all_servers.append(server)
            except Exception as e:
                logger.error(f"从提供者获取服务器列表失败: {e}")
        
        logger.info(f"从多个源共获取了 {len(all_servers)} 台唯一服务器")
        return all_servers


def create_server_provider(config: Dict[str, Any]) -> ServerListProvider:
    """
    根据配置创建服务器列表提供者
    
    Args:
        config: 配置字典，应包含:
            - source: 数据源类型 ('config_file', 'cmdb', 'multi')
            - 其他具体配置
    
    Returns:
        ServerListProvider: 服务器列表提供者
    """
    source = config.get('source', 'config_file')
    
    if source == 'config_file':
        config_path = config.get('config_path', './servers.txt')
        return ConfigFileProvider(config_path)
    
    elif source == 'cmdb':
        return CMDBProvider(
            api_url=config.get('dynamic_url', ''),
            api_key=config.get('dynamic_api_key', ''),
            timeout=config.get('timeout', 60),
            cache_enabled=config.get('cache_enabled', True),
            cache_ttl=config.get('cache_ttl', 3600)
        )
    
    elif source == 'multi':
        providers = []
        sources = config.get('sources', [])
        
        for source_config in sources:
            try:
                provider = create_server_provider(source_config)
                providers.append(provider)
            except Exception as e:
                logger.error(f"创建数据源失败: {e}")
        
        return MultiSourceProvider(providers)
    
    else:
        logger.warning(f"未知的数据源类型: {source}，使用默认的配置文件方式")
        return ConfigFileProvider('./servers.txt')
