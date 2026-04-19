"""
硬件状态检查器 - 检查电源、硬盘、CPU、内存、风扇状态
"""

import re
from typing import Dict, Any, List, Optional
import logging
from dataclasses import dataclass, field
from enum import Enum

from modules.ssh_client import SSHClient

logger = logging.getLogger(__name__)


class CheckStatus(Enum):
    """检查状态枚举"""
    NORMAL = "正常"
    WARNING = "警告"
    ERROR = "错误"
    UNKNOWN = "未知"
    FAILED = "检查失败"


@dataclass
class CheckResult:
    """检查结果数据类"""
    status: CheckStatus = CheckStatus.UNKNOWN
    details: Dict[str, Any] = field(default_factory=dict)
    raw_output: str = ""
    error_message: str = ""
    
    @property
    def is_normal(self) -> bool:
        return self.status == CheckStatus.NORMAL


class BaseHardwareChecker:
    """硬件检查器基类"""
    
    def __init__(self, ssh_client: SSHClient, timeout: int = 10):
        self.ssh = ssh_client
        self.timeout = timeout
    
    def _run_command(self, command: str) -> tuple:
        """执行命令并返回结果"""
        success, stdout, stderr = self.ssh.execute_command(command, timeout=self.timeout)
        return success, stdout, stderr
    
    def check(self) -> CheckResult:
        """执行检查 - 子类必须实现"""
        raise NotImplementedError("子类必须实现check方法")


class PowerChecker(BaseHardwareChecker):
    """电源状态检查器"""
    
    def check(self) -> CheckResult:
        """
        检查电源状态
        使用多种命令组合：
        1. ipmitool power status (如果可用)
        2. dmidecode 检查电源信息
        3. 读取/sys/class/power_supply
        4. acpi信息
        """
        result = CheckResult()
        result.details = {
            "power_supplies": [],
            "overall_status": "未知"
        }
        
        try:
            psu_count = 0
            healthy_count = 0
            
            # 方法1: 使用ipmitool检查电源状态（推荐）
            success, stdout, stderr = self._run_command("which ipmitool")
            if success:
                success, stdout, stderr = self._run_command("ipmitool sdr type 'Power Supply' 2>/dev/null || ipmitool sensor list 2>/dev/null | grep -i 'power.*supply' || true")
                result.raw_output += f"[ipmitool]\n{stdout}\n"
                
                if stdout.strip():
                    for line in stdout.strip().split('\n'):
                        if 'power' in line.lower() and 'supply' in line.lower():
                            psu_count += 1
                            parts = line.strip().split('|')
                            if len(parts) >= 2:
                                name = parts[0].strip()
                                status = parts[1].strip() if len(parts) > 1 else ""
                                
                                is_healthy = ('ok' in status.lower() or 
                                             'present' in status.lower() or
                                             'normal' in status.lower() or
                                             'on' in status.lower())
                                
                                result.details["power_supplies"].append({
                                    "name": name,
                                    "status": status,
                                    "healthy": is_healthy
                                })
                                
                                if is_healthy:
                                    healthy_count += 1
            
            # 方法2: 使用dmidecode检查电源信息
            if psu_count == 0:
                success, stdout, stderr = self._run_command("dmidecode --type 39 2>/dev/null || dmidecode --type 39 2>&1 | head -100")
                result.raw_output += f"[dmidecode]\n{stdout}\n"
                
                if stdout.strip():
                    current_psu = {}
                    for line in stdout.strip().split('\n'):
                        line = line.strip()
                        if not line:
                            if current_psu:
                                psu_count += 1
                                result.details["power_supplies"].append(current_psu)
                                current_psu = {}
                            continue
                        
                        if ':' in line:
                            key, value = line.split(':', 1)
                            key = key.strip()
                            value = value.strip()
                            
                            if 'Status' in key:
                                current_psu['status'] = value
                                is_healthy = ('ok' in value.lower() or 
                                             'good' in value.lower() or
                                             'present' in value.lower())
                                current_psu['healthy'] = is_healthy
                                if is_healthy:
                                    healthy_count += 1
                            elif 'Name' in key or 'Device' in key:
                                current_psu['name'] = value
                            elif 'Type' in key:
                                current_psu['type'] = value
                    
                    if current_psu:
                        psu_count += 1
                        result.details["power_supplies"].append(current_psu)
            
            # 方法3: 检查ACPI电源供应
            if psu_count == 0:
                success, stdout, stderr = self._run_command("ls -la /sys/class/power_supply/ 2>/dev/null || echo '无ACPI信息'")
                result.raw_output += f"[sysfs]\n{stdout}\n"
                
                success, stdout, stderr = self._run_command("for ps in /sys/class/power_supply/*; do if [ -d \"$ps\" ]; then echo \"=== $(basename $ps) ===\"; [ -f \"$ps/online\" ] && cat \"$ps/online\" 2>/dev/null; [ -f \"$ps/status\" ] && cat \"$ps/status\" 2>/dev/null; fi; done 2>/dev/null")
                if stdout.strip():
                    result.raw_output += f"[acpi]\n{stdout}\n"
                    
                    current_psu = {}
                    psu_name = ""
                    for line in stdout.strip().split('\n'):
                        if line.startswith('===') and line.endswith('==='):
                            if current_psu:
                                psu_count += 1
                                result.details["power_supplies"].append(current_psu)
                                current_psu = {}
                            psu_name = line.strip('= ')
                            current_psu['name'] = psu_name
                        elif line.strip() and psu_name:
                            if 'online' in current_psu.get('name', '') or '1' in line:
                                current_psu['status'] = "在线"
                                current_psu['healthy'] = True
                                healthy_count += 1
                            else:
                                current_psu['status'] = line
                                current_psu['healthy'] = line.lower() in ['online', 'on', '1', 'true', 'good']
                    
                    if current_psu:
                        psu_count += 1
                        result.details["power_supplies"].append(current_psu)
            
            # 确定整体状态
            result.details["psu_count"] = psu_count
            result.details["healthy_count"] = healthy_count
            
            if psu_count == 0:
                # 没有检测到电源信息，但服务器正在运行，假设电源正常
                result.status = CheckStatus.UNKNOWN
                result.details["overall_status"] = "无法获取电源状态"
                result.error_message = "无法通过标准接口获取电源状态，但服务器正常运行"
            elif healthy_count == psu_count:
                # 所有电源都正常
                result.status = CheckStatus.NORMAL
                result.details["overall_status"] = "所有电源正常"
            elif healthy_count > 0:
                # 部分电源正常
                result.status = CheckStatus.WARNING
                result.details["overall_status"] = f"部分电源异常 ({healthy_count}/{psu_count} 正常)"
            else:
                # 所有电源都异常
                result.status = CheckStatus.ERROR
                result.details["overall_status"] = "所有电源异常"
                
        except Exception as e:
            logger.exception(f"电源检查异常: {e}")
            result.status = CheckStatus.FAILED
            result.error_message = f"检查异常: {str(e)}"
        
        return result


class DiskChecker(BaseHardwareChecker):
    """硬盘状态检查器"""
    
    def check(self) -> CheckResult:
        """
        检查硬盘状态
        检查内容：
        1. 磁盘列表和挂载状态
        2. SMART健康状态
        3. RAID控制器状态
        4. 磁盘使用率
        """
        result = CheckResult()
        result.details = {
            "disks": [],
            "raid_controllers": [],
            "file_systems": [],
            "overall_status": "未知",
            "smart_check_passed": True,
            "raid_check_passed": True
        }
        
        try:
            disks_count = 0
            failed_disks = 0
            healthy_disks = 0
            
            # 方法1: 使用lsblk获取磁盘信息
            success, stdout, stderr = self._run_command("lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,ROTA,MODEL 2>/dev/null || lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT 2>/dev/null")
            result.raw_output += f"[lsblk]\n{stdout}\n"
            
            # 方法2: 使用fdisk获取分区信息
            success, stdout, stderr = self._run_command("fdisk -l 2>/dev/null | grep -E '^Disk /dev/|^/dev/' | head -50 || echo '无fdisk信息'")
            result.raw_output += f"[fdisk]\n{stdout}\n"
            
            # 方法3: 检查磁盘使用率
            success, stdout, stderr = self._run_command("df -h 2>/dev/null | grep -v tmpfs | grep -v devtmpfs || echo '无df信息'")
            result.raw_output += f"[df]\n{stdout}\n"
            
            if stdout.strip() and not stdout.startswith('无df信息'):
                for line in stdout.strip().split('\n')[1:]:  # 跳过标题行
                    if line.strip():
                        parts = line.split()
                        if len(parts) >= 6:
                            filesystem = parts[0]
                            size = parts[1]
                            used = parts[2]
                            available = parts[3]
                            use_percent = parts[4]
                            mount_point = parts[5]
                            
                            use_num = int(use_percent.replace('%', ''))
                            
                            fs_info = {
                                "filesystem": filesystem,
                                "size": size,
                                "used": used,
                                "available": available,
                                "use_percent": use_percent,
                                "mount_point": mount_point,
                                "status": "正常"
                            }
                            
                            if use_num >= 90:
                                fs_info["status"] = "严重"
                                result.details["smart_check_passed"] = False
                            elif use_num >= 80:
                                fs_info["status"] = "警告"
                            
                            result.details["file_systems"].append(fs_info)
            
            # 方法4: 检查SMART状态 (需要smartmontools)
            success, stdout, stderr = self._run_command("which smartctl")
            if success:
                # 获取所有磁盘设备
                success, stdout, stderr = self._run_command("ls /dev/sd[a-z] 2>/dev/null || ls /dev/nvme[0-9]n[0-9] 2>/dev/null || ls /dev/hd[a-z] 2>/dev/null || echo ''")
                
                if stdout.strip():
                    for disk in stdout.strip().split():
                        disks_count += 1
                        disk_info = {
                            "device": disk,
                            "smart_health": "未知",
                            "smart_check_supported": False,
                            "model": "",
                            "serial": "",
                            "capacity": "",
                            "reallocated_sectors": 0,
                            "current_pending_sector": 0,
                            "offline_uncorrectable": 0,
                            "temperature": None,
                            "power_on_hours": None,
                            "healthy": True
                        }
                        
                        # 检查SMART健康状态
                        success, smart_out, smart_err = self._run_command(f"smartctl -H {disk} 2>/dev/null")
                        disk_info["smart_raw"] = smart_out
                        
                        if 'PASSED' in smart_out or 'OK' in smart_out:
                            disk_info["smart_health"] = "PASSED"
                            disk_info["smart_check_supported"] = True
                            healthy_disks += 1
                        elif 'FAILED' in smart_out:
                            disk_info["smart_health"] = "FAILED"
                            disk_info["smart_check_supported"] = True
                            disk_info["healthy"] = False
                            failed_disks += 1
                            result.details["smart_check_passed"] = False
                        else:
                            disk_info["smart_check_supported"] = False
                            healthy_disks += 1
                        
                        # 获取详细SMART信息
                        success, smart_attr, smart_err = self._run_command(f"smartctl -A {disk} 2>/dev/null || smartctl -a {disk} 2>/dev/null")
                        
                        for line in smart_attr.split('\n'):
                            line_lower = line.lower()
                            if 'reallocated' in line_lower:
                                # 查找重映射扇区数 (ID 5)
                                match = re.search(r'\s+5\s+Reallocated_Sector_Ct[^\n]*?(\d+)', line, re.IGNORECASE)
                                if match:
                                    disk_info["reallocated_sectors"] = int(match.group(1))
                                    if int(match.group(1)) > 0:
                                        disk_info["healthy"] = False
                                        result.details["smart_check_passed"] = False
                            
                            if 'pending' in line_lower or 'current_pending' in line_lower:
                                # 待映射扇区数 (ID 197)
                                match = re.search(r'\s+197\s+Current_Pending_Sector[^\n]*?(\d+)', line, re.IGNORECASE)
                                if match:
                                    disk_info["current_pending_sector"] = int(match.group(1))
                                    if int(match.group(1)) > 0:
                                        disk_info["healthy"] = False
                                        result.details["smart_check_passed"] = False
                            
                            if 'uncorrectable' in line_lower or 'offline_uncorrectable' in line_lower:
                                # 离线不可纠正错误 (ID 198)
                                match = re.search(r'\s+198\s+Offline_Uncorrectable[^\n]*?(\d+)', line, re.IGNORECASE)
                                if match:
                                    disk_info["offline_uncorrectable"] = int(match.group(1))
                                    if int(match.group(1)) > 0:
                                        disk_info["healthy"] = False
                                        result.details["smart_check_passed"] = False
                            
                            if 'temperature' in line_lower and 'cel' in line_lower:
                                # 温度 (ID 194)
                                match = re.search(r'\s+194\s+Temperature_Celsius[^\n]*?(\d+)', line, re.IGNORECASE)
                                if match:
                                    disk_info["temperature"] = int(match.group(1))
                        
                        # 获取型号信息
                        success, info_out, info_err = self._run_command(f"smartctl -i {disk} 2>/dev/null")
                        for line in info_out.split('\n'):
                            if 'Model Family' in line or 'Device Model' in line:
                                disk_info["model"] = line.split(':', 1)[1].strip() if ':' in line else ""
                            elif 'Serial Number' in line:
                                disk_info["serial"] = line.split(':', 1)[1].strip() if ':' in line else ""
                            elif 'User Capacity' in line:
                                disk_info["capacity"] = line.split(':', 1)[1].strip() if ':' in line else ""
                        
                        result.details["disks"].append(disk_info)
            
            # 方法5: 检查RAID控制器 (MegaCLI/storcli)
            # 检查MegaCLI
            success, stdout, stderr = self._run_command("which MegaCli64 2>/dev/null || which MegaCli 2>/dev/null || which megacli 2>/dev/null || which storcli64 2>/dev/null || which storcli 2>/dev/null")
            
            if success:
                megacli_path = stdout.strip().split('\n')[0]
                
                # 检查是否有MegaCLI
                if 'MegaCli' in megacli_path:
                    # 获取适配器信息
                    success, stdout, stderr = self._run_command(f"{megacli_path} -AdpAllInfo -aAll 2>/dev/null")
                    result.raw_output += f"[MegaCLI]\n{stdout}\n"
                    
                    # 检查物理磁盘状态
                    success, stdout, stderr = self._run_command(f"{megacli_path} -PDList -aAll 2>/dev/null")
                    result.raw_output += f"[MegaCLI PDList]\n{stdout}\n"
                    
                    # 检查虚拟磁盘状态
                    success, stdout, stderr = self._run_command(f"{megacli_path} -LDInfo -Lall -aAll 2>/dev/null")
                    result.raw_output += f"[MegaCLI LDInfo]\n{stdout}\n"
                    
                    # 解析物理磁盘状态
                    current_pd = {}
                    for line in stdout.split('\n'):
                        line = line.strip()
                        if ':' in line:
                            key, value = line.split(':', 1)
                            key = key.strip()
                            value = value.strip()
                            
                            if 'Slot Number' in key:
                                if current_pd:
                                    disks_count += 1
                                    is_healthy = current_pd.get('Firmware state', '').lower() in ['online, spun up', 'online', 'jbod']
                                    current_pd['healthy'] = is_healthy
                                    if is_healthy:
                                        healthy_disks += 1
                                    else:
                                        failed_disks += 1
                                        result.details["raid_check_passed"] = False
                                    result.details["disks"].append(current_pd)
                                current_pd = {"Slot Number": value, "type": "physical_disk"}
                            elif current_pd:
                                current_pd[key] = value
                    
                    if current_pd:
                        disks_count += 1
                        is_healthy = current_pd.get('Firmware state', '').lower() in ['online, spun up', 'online', 'jbod']
                        current_pd['healthy'] = is_healthy
                        if is_healthy:
                            healthy_disks += 1
                        else:
                            failed_disks += 1
                            result.details["raid_check_passed"] = False
                        result.details["disks"].append(current_pd)
                
                # 检查是否有storcli
                elif 'storcli' in megacli_path:
                    # 获取控制器信息
                    success, stdout, stderr = self._run_command(f"{megacli_path} show all 2>/dev/null")
                    result.raw_output += f"[storcli]\n{stdout}\n"
                    
                    # 检查物理磁盘
                    success, stdout, stderr = self._run_command(f"{megacli_path} /c0/eall/sall show 2>/dev/null")
                    result.raw_output += f"[storcli PD]\n{stdout}\n"
            
            # 确定整体状态
            result.details["disks_count"] = disks_count
            result.details["healthy_disks"] = healthy_disks
            result.details["failed_disks"] = failed_disks
            
            # 检查文件系统状态
            fs_warning = any(fs["status"] != "正常" for fs in result.details["file_systems"])
            
            if disks_count == 0:
                # 没有检测到详细磁盘信息，但文件系统正常
                if not fs_warning and result.details["file_systems"]:
                    result.status = CheckStatus.NORMAL
                    result.details["overall_status"] = "文件系统正常运行"
                else:
                    result.status = CheckStatus.UNKNOWN
                    result.details["overall_status"] = "无法获取详细磁盘状态"
            elif failed_disks > 0 or not result.details["smart_check_passed"]:
                result.status = CheckStatus.ERROR
                result.details["overall_status"] = f"磁盘异常 (失败: {failed_disks}, 总数: {disks_count})"
            elif healthy_disks < disks_count:
                result.status = CheckStatus.WARNING
                result.details["overall_status"] = f"部分磁盘状态需要关注 ({healthy_disks}/{disks_count} 正常)"
            elif fs_warning:
                result.status = CheckStatus.WARNING
                result.details["overall_status"] = "磁盘空间使用率过高"
            else:
                result.status = CheckStatus.NORMAL
                result.details["overall_status"] = "所有磁盘正常"
                
        except Exception as e:
            logger.exception(f"硬盘检查异常: {e}")
            result.status = CheckStatus.FAILED
            result.error_message = f"检查异常: {str(e)}"
        
        return result


class CPUChecker(BaseHardwareChecker):
    """CPU状态检查器"""
    
    def check(self) -> CheckResult:
        """
        检查CPU状态
        检查内容：
        1. CPU型号和数量
        2. CPU使用率
        3. CPU温度
        4. 负载平均值
        5. CPU错误状态
        """
        result = CheckResult()
        result.details = {
            "cpu_info": {},
            "usage": {},
            "temperature": [],
            "load_average": {},
            "overall_status": "未知"
        }
        
        try:
            # 方法1: 获取CPU信息
            success, stdout, stderr = self._run_command("cat /proc/cpuinfo 2>/dev/null")
            result.raw_output += f"[cpuinfo]\n{stdout}\n"
            
            if stdout.strip():
                processor_count = 0
                model_name = ""
                cpu_mhz = ""
                cache_size = ""
                
                for line in stdout.strip().split('\n'):
                    if ':' in line:
                        key, value = line.split(':', 1)
                        key = key.strip()
                        value = value.strip()
                        
                        if key == 'processor':
                            processor_count += 1
                        elif key == 'model name' and not model_name:
                            model_name = value
                        elif key == 'cpu MHz' and not cpu_mhz:
                            cpu_mhz = value
                        elif key == 'cache size' and not cache_size:
                            cache_size = value
                
                result.details["cpu_info"] = {
                    "processor_count": processor_count,
                    "model_name": model_name,
                    "cpu_mhz": cpu_mhz,
                    "cache_size": cache_size
                }
            
            # 方法2: 获取CPU使用率 (使用top或mpstat)
            success, stdout, stderr = self._run_command("top -bn1 2>/dev/null | grep -E '^%Cpu|^CPU:' | head -10 || mpstat 1 1 2>/dev/null | tail -5")
            result.raw_output += f"[cpu_usage]\n{stdout}\n"
            
            # 解析CPU使用率
            user_cpu = 0.0
            system_cpu = 0.0
            idle_cpu = 100.0
            
            for line in stdout.strip().split('\n'):
                line_lower = line.lower()
                if '%cpu' in line_lower or 'cpu' in line_lower:
                    # 提取CPU使用率数值
                    # 格式如: %Cpu(s):  0.0 us,  0.0 sy,  0.0 ni,100.0 id,  0.0 wa,  0.0 hi,  0.0 si,  0.0 st
                    parts = line.replace(',', ' ').split()
                    for i, part in enumerate(parts):
                        if 'us' in part.lower() or 'user' in part.lower():
                            try:
                                user_cpu = float(parts[i-1])
                            except (ValueError, IndexError):
                                pass
                        elif 'sy' in part.lower() or 'system' in part.lower():
                            try:
                                system_cpu = float(parts[i-1])
                            except (ValueError, IndexError):
                                pass
                        elif 'id' in part.lower() or 'idle' in part.lower():
                            try:
                                idle_cpu = float(parts[i-1])
                            except (ValueError, IndexError):
                                pass
            
            total_usage = 100.0 - idle_cpu
            result.details["usage"] = {
                "user": round(user_cpu, 2),
                "system": round(system_cpu, 2),
                "idle": round(idle_cpu, 2),
                "total_usage": round(total_usage, 2)
            }
            
            # 方法3: 获取负载平均值
            success, stdout, stderr = self._run_command("cat /proc/loadavg 2>/dev/null || uptime 2>/dev/null")
            result.raw_output += f"[loadavg]\n{stdout}\n"
            
            if stdout.strip():
                # 解析负载值
                load_parts = stdout.split()
                try:
                    load_1 = float(load_parts[0])
                    load_5 = float(load_parts[1])
                    load_15 = float(load_parts[2])
                    
                    result.details["load_average"] = {
                        "load_1": load_1,
                        "load_5": load_5,
                        "load_15": load_15
                    }
                except (ValueError, IndexError):
                    pass
            
            # 方法4: 检查CPU温度 (使用sensors或ipmitool)
            success, stdout, stderr = self._run_command("which sensors 2>/dev/null")
            if success:
                success, stdout, stderr = self._run_command("sensors 2>/dev/null")
                result.raw_output += f"[sensors]\n{stdout}\n"
                
                # 解析温度
                current_temp = None
                for line in stdout.strip().split('\n'):
                    line_lower = line.lower()
                    if 'cpu' in line_lower or 'core' in line_lower:
                        # 查找温度值 (格式: +45.0°C 或 45°C)
                        temp_match = re.search(r'([+-]?\d+\.?\d*)\s*°?\s*[CF]', line, re.IGNORECASE)
                        if temp_match:
                            temp_value = float(temp_match.group(1))
                            result.details["temperature"].append({
                                "source": line.strip(),
                                "value": temp_value
                            })
                            if current_temp is None or temp_value > current_temp:
                                current_temp = temp_value
                
                if current_temp:
                    result.details["cpu_info"]["current_temperature"] = current_temp
            
            # 方法5: 使用ipmitool检查CPU温度
            if not result.details["temperature"]:
                success, stdout, stderr = self._run_command("which ipmitool 2>/dev/null")
                if success:
                    success, stdout, stderr = self._run_command("ipmitool sdr type Temperature 2>/dev/null || ipmitool sensor list 2>/dev/null | grep -i temp")
                    result.raw_output += f"[ipmitool_temp]\n{stdout}\n"
                    
                    if stdout.strip():
                        for line in stdout.strip().split('\n'):
                            if 'cpu' in line.lower() or 'temp' in line.lower():
                                parts = line.strip().split('|')
                                if len(parts) >= 2:
                                    name = parts[0].strip()
                                    temp_str = parts[1].strip()
                                    
                                    temp_match = re.search(r'(\d+\.?\d*)', temp_str)
                                    if temp_match:
                                        try:
                                            temp_value = float(temp_match.group(1))
                                            result.details["temperature"].append({
                                                "source": name,
                                                "value": temp_value
                                            })
                                        except ValueError:
                                            pass
            
            # 确定整体状态
            status = CheckStatus.NORMAL
            status_reasons = []
            
            # 检查CPU使用率
            if total_usage > 90:
                status = CheckStatus.ERROR
                status_reasons.append(f"CPU使用率过高 ({total_usage}%)")
            elif total_usage > 80:
                if status == CheckStatus.NORMAL:
                    status = CheckStatus.WARNING
                status_reasons.append(f"CPU使用率较高 ({total_usage}%)")
            
            # 检查负载
            processor_count = result.details["cpu_info"].get("processor_count", 1)
            load_1 = result.details["load_average"].get("load_1", 0)
            
            if load_1 > processor_count * 2:
                status = CheckStatus.ERROR
                status_reasons.append(f"CPU负载过高 (1分钟负载: {load_1}, CPU核心数: {processor_count})")
            elif load_1 > processor_count:
                if status == CheckStatus.NORMAL:
                    status = CheckStatus.WARNING
                status_reasons.append(f"CPU负载较高 (1分钟负载: {load_1}, CPU核心数: {processor_count})")
            
            # 检查温度
            if result.details["temperature"]:
                max_temp = max(t["value"] for t in result.details["temperature"])
                if max_temp > 90:
                    status = CheckStatus.ERROR
                    status_reasons.append(f"CPU温度过高 ({max_temp}°C)")
                elif max_temp > 80:
                    if status == CheckStatus.NORMAL:
                        status = CheckStatus.WARNING
                    status_reasons.append(f"CPU温度较高 ({max_temp}°C)")
            
            result.status = status
            if status_reasons:
                result.details["overall_status"] = "; ".join(status_reasons)
            elif status == CheckStatus.NORMAL:
                result.details["overall_status"] = "CPU运行正常"
            else:
                result.details["overall_status"] = "CPU状态未知"
                
        except Exception as e:
            logger.exception(f"CPU检查异常: {e}")
            result.status = CheckStatus.FAILED
            result.error_message = f"检查异常: {str(e)}"
        
        return result


class MemoryChecker(BaseHardwareChecker):
    """内存状态检查器"""
    
    def check(self) -> CheckResult:
        """
        检查内存状态
        检查内容：
        1. 内存总量和使用率
        2. Swap使用情况
        3. ECC错误状态
        4. 内存硬件信息
        """
        result = CheckResult()
        result.details = {
            "memory_info": {},
            "usage": {},
            "swap": {},
            "ecc_errors": [],
            "hardware_info": [],
            "overall_status": "未知"
        }
        
        try:
            # 方法1: 获取内存使用情况
            success, stdout, stderr = self._run_command("free -m 2>/dev/null")
            result.raw_output += f"[free]\n{stdout}\n"
            
            if stdout.strip():
                lines = stdout.strip().split('\n')
                for line in lines:
                    parts = line.split()
                    if not parts:
                        continue
                    
                    if parts[0] == 'Mem:':
                        total_mem = int(parts[1]) if len(parts) > 1 else 0
                        used_mem = int(parts[2]) if len(parts) > 2 else 0
                        free_mem = int(parts[3]) if len(parts) > 3 else 0
                        available_mem = int(parts[6]) if len(parts) > 6 else 0
                        
                        usage_percent = (used_mem / total_mem * 100) if total_mem > 0 else 0
                        
                        result.details["usage"] = {
                            "total_mb": total_mem,
                            "used_mb": used_mem,
                            "free_mb": free_mem,
                            "available_mb": available_mem,
                            "usage_percent": round(usage_percent, 2)
                        }
                        result.details["memory_info"]["total_gb"] = round(total_mem / 1024, 2)
                    
                    elif parts[0] == 'Swap:':
                        total_swap = int(parts[1]) if len(parts) > 1 else 0
                        used_swap = int(parts[2]) if len(parts) > 2 else 0
                        free_swap = int(parts[3]) if len(parts) > 3 else 0
                        
                        swap_percent = (used_swap / total_swap * 100) if total_swap > 0 else 0
                        
                        result.details["swap"] = {
                            "total_mb": total_swap,
                            "used_mb": used_swap,
                            "free_mb": free_swap,
                            "usage_percent": round(swap_percent, 2)
                        }
            
            # 方法2: 获取详细内存信息
            success, stdout, stderr = self._run_command("cat /proc/meminfo 2>/dev/null")
            result.raw_output += f"[meminfo]\n{stdout}\n"
            
            # 方法3: 检查ECC错误 (使用ipmitool或dmidecode)
            success, stdout, stderr = self._run_command("which ipmitool 2>/dev/null")
            if success:
                # 检查内存传感器
                success, stdout, stderr = self._run_command("ipmitool sdr type Memory 2>/dev/null || ipmitool sensor list 2>/dev/null | grep -i mem")
                result.raw_output += f"[ipmitool_mem]\n{stdout}\n"
                
                if stdout.strip():
                    for line in stdout.strip().split('\n'):
                        line_lower = line.lower()
                        if 'ecc' in line_lower or 'error' in line_lower or 'memory' in line_lower:
                            result.details["ecc_errors"].append({
                                "raw": line.strip(),
                                "status": "正常" if ('ok' in line_lower or 'normal' in line_lower) else "异常"
                            })
            
            # 方法4: 使用dmidecode检查内存硬件信息
            success, stdout, stderr = self._run_command("dmidecode --type 17 2>/dev/null | head -200")
            result.raw_output += f"[dmidecode_mem]\n{stdout}\n"
            
            if stdout.strip():
                current_dimm = {}
                for line in stdout.strip().split('\n'):
                    line = line.strip()
                    if not line:
                        if current_dimm:
                            result.details["hardware_info"].append(current_dimm)
                            current_dimm = {}
                        continue
                    
                    if ':' in line:
                        key, value = line.split(':', 1)
                        key = key.strip()
                        value = value.strip()
                        
                        if key in ['Size', 'Form Factor', 'Type', 'Speed', 'Manufacturer', 'Serial Number', 'Part Number', 'Locator']:
                            current_dimm[key] = value
            
            # 确定整体状态
            status = CheckStatus.NORMAL
            status_reasons = []
            
            # 检查内存使用率
            usage_percent = result.details["usage"].get("usage_percent", 0)
            if usage_percent > 90:
                status = CheckStatus.ERROR
                status_reasons.append(f"内存使用率过高 ({usage_percent}%)")
            elif usage_percent > 80:
                if status == CheckStatus.NORMAL:
                    status = CheckStatus.WARNING
                status_reasons.append(f"内存使用率较高 ({usage_percent}%)")
            
            # 检查Swap使用
            swap_percent = result.details["swap"].get("usage_percent", 0)
            if swap_percent > 50:
                if status == CheckStatus.NORMAL:
                    status = CheckStatus.WARNING
                status_reasons.append(f"Swap使用率较高 ({swap_percent}%)")
            
            # 检查ECC错误
            ecc_errors = result.details["ecc_errors"]
            for ecc in ecc_errors:
                if ecc.get("status") == "异常":
                    if status == CheckStatus.NORMAL:
                        status = CheckStatus.WARNING
                    status_reasons.append("检测到内存ECC错误")
                    break
            
            result.status = status
            if status_reasons:
                result.details["overall_status"] = "; ".join(status_reasons)
            elif status == CheckStatus.NORMAL:
                result.details["overall_status"] = "内存运行正常"
            else:
                result.details["overall_status"] = "内存状态未知"
                
        except Exception as e:
            logger.exception(f"内存检查异常: {e}")
            result.status = CheckStatus.FAILED
            result.error_message = f"检查异常: {str(e)}"
        
        return result


class FanChecker(BaseHardwareChecker):
    """风扇状态检查器"""
    
    def check(self) -> CheckResult:
        """
        检查风扇状态
        检查内容：
        1. 风扇转速
        2. 风扇状态
        3. 系统温度
        """
        result = CheckResult()
        result.details = {
            "fans": [],
            "system_temperature": [],
            "overall_status": "未知",
            "fan_count": 0,
            "healthy_fans": 0
        }
        
        try:
            fan_count = 0
            healthy_fans = 0
            
            # 方法1: 使用ipmitool检查风扇状态（推荐）
            success, stdout, stderr = self._run_command("which ipmitool 2>/dev/null")
            if success:
                # 检查风扇传感器
                success, stdout, stderr = self._run_command("ipmitool sdr type Fan 2>/dev/null || ipmitool sensor list 2>/dev/null | grep -i fan")
                result.raw_output += f"[ipmitool_fan]\n{stdout}\n"
                
                if stdout.strip():
                    for line in stdout.strip().split('\n'):
                        line_lower = line.lower()
                        if 'fan' in line_lower:
                            fan_count += 1
                            parts = line.strip().split('|')
                            
                            fan_info = {
                                "name": "",
                                "speed_rpm": None,
                                "status": "未知",
                                "healthy": False,
                                "raw": line.strip()
                            }
                            
                            if len(parts) >= 2:
                                name = parts[0].strip()
                                fan_info["name"] = name
                                
                                # 解析转速
                                speed_match = re.search(r'(\d+)', parts[1].strip())
                                if speed_match:
                                    try:
                                        fan_info["speed_rpm"] = int(speed_match.group(1))
                                    except ValueError:
                                        pass
                                
                                # 检查状态
                                status_part = parts[2].strip() if len(parts) > 2 else parts[1].strip()
                                status_lower = status_part.lower()
                                
                                if 'ok' in status_lower or 'normal' in status_lower:
                                    fan_info["status"] = "正常"
                                    fan_info["healthy"] = True
                                    healthy_fans += 1
                                elif 'ns' in status_lower or 'not present' in status_lower:
                                    fan_info["status"] = "未安装"
                                    fan_info["healthy"] = True  # 未安装的风扇不视为故障
                                    healthy_fans += 1
                                else:
                                    fan_info["status"] = "异常"
                                    fan_info["healthy"] = False
                            
                            result.details["fans"].append(fan_info)
            
            # 方法2: 使用sensors检查风扇转速
            if fan_count == 0:
                success, stdout, stderr = self._run_command("which sensors 2>/dev/null")
                if success:
                    success, stdout, stderr = self._run_command("sensors 2>/dev/null")
                    result.raw_output += f"[sensors]\n{stdout}\n"
                    
                    # 解析风扇信息
                    for line in stdout.strip().split('\n'):
                        line_lower = line.lower()
                        if 'fan' in line_lower and ('rpm' in line_lower or ':' in line):
                            fan_count += 1
                            fan_info = {
                                "name": "",
                                "speed_rpm": None,
                                "status": "未知",
                                "healthy": True,
                                "raw": line.strip()
                            }
                            
                            # 提取名称
                            if ':' in line:
                                name_part = line.split(':')[0].strip()
                                fan_info["name"] = name_part
                            
                            # 提取转速
                            rpm_match = re.search(r'(\d+)\s*rpm', line, re.IGNORECASE)
                            if rpm_match:
                                try:
                                    rpm = int(rpm_match.group(1))
                                    fan_info["speed_rpm"] = rpm
                                    
                                    # 简单的健康检查：转速应该大于0
                                    if rpm > 0:
                                        fan_info["status"] = "正常"
                                        fan_info["healthy"] = True
                                        healthy_fans += 1
                                    else:
                                        fan_info["status"] = "异常（转速为0）"
                                        fan_info["healthy"] = False
                                except ValueError:
                                    pass
                            
                            result.details["fans"].append(fan_info)
            
            # 方法3: 检查/sys/class/hwmon
            if fan_count == 0:
                success, stdout, stderr = self._run_command("ls -la /sys/class/hwmon/ 2>/dev/null || echo '无hwmon'")
                result.raw_output += f"[hwmon_list]\n{stdout}\n"
                
                if not stdout.startswith('无hwmon'):
                    # 遍历hwmon查找风扇信息
                    success, stdout, stderr = self._run_command("for hwmon in /sys/class/hwmon/hwmon*; do if [ -d \"$hwmon\" ]; then echo \"=== $(basename $hwmon) ===\"; [ -f \"$hwmon/name\" ] && cat \"$hwmon/name\"; for i in 1 2 3 4 5 6 7 8; do [ -f \"$hwmon/fan${i}_input\" ] && echo \"fan${i}_input: $(cat $hwmon/fan${i}_input)\"; done; fi; done 2>/dev/null")
                    result.raw_output += f"[hwmon_fans]\n{stdout}\n"
                    
                    if stdout.strip():
                        current_hwmon = ""
                        for line in stdout.strip().split('\n'):
                            if line.startswith('===') and line.endswith('==='):
                                current_hwmon = line.strip('= ')
                            elif 'fan' in line.lower() and '_input' in line:
                                fan_count += 1
                                parts = line.split(':')
                                if len(parts) >= 2:
                                    fan_name = f"{current_hwmon}/{parts[0].strip()}"
                                    try:
                                        rpm = int(parts[1].strip())
                                        fan_info = {
                                            "name": fan_name,
                                            "speed_rpm": rpm,
                                            "status": "正常" if rpm > 0 else "异常",
                                            "healthy": rpm > 0,
                                            "raw": line
                                        }
                                        if rpm > 0:
                                            healthy_fans += 1
                                        result.details["fans"].append(fan_info)
                                    except ValueError:
                                        pass
            
            # 方法4: 检查系统温度作为辅助指标
            success, stdout, stderr = self._run_command("which ipmitool 2>/dev/null")
            if success:
                success, stdout, stderr = self._run_command("ipmitool sdr type Temperature 2>/dev/null")
                result.raw_output += f"[ipmitool_temp]\n{stdout}\n"
                
                if stdout.strip():
                    for line in stdout.strip().split('\n'):
                        parts = line.strip().split('|')
                        if len(parts) >= 2:
                            temp_info = {
                                "name": parts[0].strip(),
                                "value_str": parts[1].strip(),
                                "status": parts[2].strip() if len(parts) > 2 else "未知"
                            }
                            
                            # 尝试提取温度值
                            temp_match = re.search(r'(\d+\.?\d*)', parts[1].strip())
                            if temp_match:
                                try:
                                    temp_info["value"] = float(temp_match.group(1))
                                except ValueError:
                                    pass
                            
                            result.details["system_temperature"].append(temp_info)
            
            # 更新计数
            result.details["fan_count"] = fan_count
            result.details["healthy_fans"] = healthy_fans
            
            # 确定整体状态
            if fan_count == 0:
                # 没有检测到风扇信息，但服务器正在运行
                result.status = CheckStatus.UNKNOWN
                result.details["overall_status"] = "无法获取风扇状态信息"
                result.error_message = "无法通过标准接口获取风扇状态，但服务器正常运行"
            elif healthy_fans < fan_count:
                # 有异常风扇
                result.status = CheckStatus.ERROR
                result.details["overall_status"] = f"风扇异常 (正常: {healthy_fans}, 总数: {fan_count})"
            else:
                # 所有风扇正常
                result.status = CheckStatus.NORMAL
                result.details["overall_status"] = f"所有风扇正常运行 ({healthy_fans}个风扇)"
                
        except Exception as e:
            logger.exception(f"风扇检查异常: {e}")
            result.status = CheckStatus.FAILED
            result.error_message = f"检查异常: {str(e)}"
        
        return result
