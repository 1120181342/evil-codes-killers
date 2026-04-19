"""
XLSX输出模块 - 生成巡检报告
"""

import os
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
from openpyxl.utils.dataframe import dataframe_to_rows

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.concurrent_inspector import ServerInspectionResult, CheckStatus

logger = logging.getLogger(__name__)


class ExcelReportGenerator:
    """Excel巡检报告生成器"""
    
    # 状态颜色定义
    STATUS_COLORS = {
        CheckStatus.NORMAL: {
            'fill': '00C851',  # 绿色
            'font': 'FFFFFF'    # 白色
        },
        CheckStatus.WARNING: {
            'fill': 'FFBB33',  # 橙色
            'font': '000000'    # 黑色
        },
        CheckStatus.ERROR: {
            'fill': 'FF4444',  # 红色
            'font': 'FFFFFF'    # 白色
        },
        CheckStatus.FAILED: {
            'fill': 'CC0000',  # 深红色
            'font': 'FFFFFF'    # 白色
        },
        CheckStatus.UNKNOWN: {
            'fill': 'AAAAAA',  # 灰色
            'font': 'FFFFFF'    # 白色
        }
    }
    
    def __init__(self, output_dir: str = "./reports"):
        """
        初始化报告生成器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        self._ensure_output_dir()
        
        # 定义样式
        self.header_font = Font(bold=True, size=12, color="FFFFFF")
        self.header_fill = PatternFill(start_color="3366CC", end_color="3366CC", fill_type="solid")
        self.header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        self.thin_border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        self.cell_alignment = Alignment(horizontal="center", vertical="center")
        self.left_alignment = Alignment(horizontal="left", vertical="center")
    
    def _ensure_output_dir(self):
        """确保输出目录存在"""
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            logger.info(f"创建输出目录: {self.output_dir}")
    
    def _get_status_style(self, status: CheckStatus) -> Dict[str, Any]:
        """
        获取状态对应的样式
        
        Args:
            status: 检查状态
            
        Returns:
            Dict: 样式定义
        """
        return self.STATUS_COLORS.get(status, self.STATUS_COLORS[CheckStatus.UNKNOWN])
    
    def _apply_status_style(self, cell, status: CheckStatus):
        """
        应用状态样式到单元格
        
        Args:
            cell: Excel单元格
            status: 检查状态
        """
        style = self._get_status_style(status)
        cell.fill = PatternFill(
            start_color=style['fill'],
            end_color=style['fill'],
            fill_type="solid"
        )
        cell.font = Font(color=style['font'], bold=True)
        cell.alignment = self.cell_alignment
        cell.border = self.thin_border
    
    def generate_report(self,
                        results: List[ServerInspectionResult],
                        summary: Dict[str, Any],
                        filename: Optional[str] = None) -> str:
        """
        生成完整的巡检报告
        
        Args:
            results: 巡检结果列表
            summary: 摘要信息
            filename: 输出文件名（可选）
            
        Returns:
            str: 生成的文件路径
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"inspection_report_{timestamp}.xlsx"
        
        filepath = os.path.join(self.output_dir, filename)
        
        logger.info(f"正在生成巡检报告: {filepath}")
        
        # 创建工作簿
        wb = Workbook()
        
        # 创建摘要工作表
        self._create_summary_sheet(wb, summary, results)
        
        # 创建详细信息工作表
        self._create_detail_sheet(wb, results)
        
        # 创建按状态分类的工作表
        self._create_status_sheets(wb, results)
        
        # 保存工作簿
        wb.save(filepath)
        
        logger.info(f"巡检报告已生成: {filepath}")
        
        return filepath
    
    def _create_summary_sheet(self, wb: Workbook, summary: Dict[str, Any], 
                               results: List[ServerInspectionResult]):
        """
        创建摘要工作表
        
        Args:
            wb: 工作簿
            summary: 摘要信息
            results: 巡检结果
        """
        ws = wb.active
        ws.title = "巡检摘要"
        
        # 标题
        ws.merge_cells('A1:F2')
        title_cell = ws['A1']
        title_cell.value = "华为5280HF服务器集群巡检报告"
        title_cell.font = Font(bold=True, size=20, color="3366CC")
        title_cell.alignment = Alignment(horizontal="center", vertical="center")
        
        # 报告信息
        current_row = 4
        
        # 基本信息区域
        ws.merge_cells(f'A{current_row}:B{current_row}')
        info_title = ws[f'A{current_row}']
        info_title.value = "报告基本信息"
        info_title.font = Font(bold=True, size=14)
        current_row += 1
        
        info_items = [
            ("生成时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("总服务器数", summary.get('total_servers', 0)),
            ("成功连接", summary.get('connected', 0)),
            ("连接失败", summary.get('not_connected', 0)),
            ("巡检耗时", f"{summary.get('elapsed_seconds', 0):.2f} 秒")
        ]
        
        for label, value in info_items:
            ws[f'A{current_row}'].value = label
            ws[f'A{current_row}'].font = Font(bold=True)
            ws[f'A{current_row}'].border = self.thin_border
            ws[f'B{current_row}'].value = value
            ws[f'B{current_row}'].border = self.thin_border
            current_row += 1
        
        current_row += 2
        
        # 状态分布
        ws.merge_cells(f'A{current_row}:B{current_row}')
        status_title = ws[f'A{current_row}']
        status_title.value = "整体状态分布"
        status_title.font = Font(bold=True, size=14)
        current_row += 1
        
        # 表头
        ws[f'A{current_row}'].value = "状态"
        ws[f'A{current_row}'].font = self.header_font
        ws[f'A{current_row}'].fill = self.header_fill
        ws[f'A{current_row}'].alignment = self.header_alignment
        ws[f'A{current_row}'].border = self.thin_border
        
        ws[f'B{current_row}'].value = "服务器数量"
        ws[f'B{current_row}'].font = self.header_font
        ws[f'B{current_row}'].fill = self.header_fill
        ws[f'B{current_row}'].alignment = self.header_alignment
        ws[f'B{current_row}'].border = self.thin_border
        
        ws[f'C{current_row}'].value = "占比"
        ws[f'C{current_row}'].font = self.header_font
        ws[f'C{current_row}'].fill = self.header_fill
        ws[f'C{current_row}'].alignment = self.header_alignment
        ws[f'C{current_row}'].border = self.thin_border
        
        current_row += 1
        
        status_distribution = summary.get('status_distribution', {})
        total = summary.get('total_servers', 0)
        
        for status_name, count in status_distribution.items():
            ws[f'A{current_row}'].value = status_name
            ws[f'A{current_row}'].border = self.thin_border
            ws[f'A{current_row}'].alignment = self.left_alignment
            
            ws[f'B{current_row}'].value = count
            ws[f'B{current_row}'].border = self.thin_border
            ws[f'B{current_row}'].alignment = self.cell_alignment
            
            percentage = (count / total * 100) if total > 0 else 0
            ws[f'C{current_row}'].value = f"{percentage:.2f}%"
            ws[f'C{current_row}'].border = self.thin_border
            ws[f'C{current_row}'].alignment = self.cell_alignment
            
            # 应用颜色
            status_map = {
                "正常": CheckStatus.NORMAL,
                "警告": CheckStatus.WARNING,
                "错误": CheckStatus.ERROR,
                "检查失败": CheckStatus.FAILED,
                "未知": CheckStatus.UNKNOWN
            }
            if status_name in status_map:
                self._apply_status_style(ws[f'A{current_row}'], status_map[status_name])
            
            current_row += 1
        
        current_row += 2
        
        # 各组件状态统计
        ws.merge_cells(f'A{current_row}:E{current_row}')
        component_title = ws[f'A{current_row}']
        component_title.value = "各组件状态统计"
        component_title.font = Font(bold=True, size=14)
        current_row += 1
        
        # 表头
        headers = ["组件", "正常", "警告", "错误", "未知"]
        for col, header in enumerate(headers, start=1):
            cell = ws.cell(row=current_row, column=col)
            cell.value = header
            cell.font = self.header_font
            cell.fill = self.header_fill
            cell.alignment = self.header_alignment
            cell.border = self.thin_border
        
        current_row += 1
        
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
            ws.cell(row=current_row, column=1).value = comp_name
            ws.cell(row=current_row, column=1).border = self.thin_border
            ws.cell(row=current_row, column=1).alignment = self.left_alignment
            ws.cell(row=current_row, column=1).font = Font(bold=True)
            
            # 正常
            normal_count = comp_data.get('正常', 0)
            normal_cell = ws.cell(row=current_row, column=2)
            normal_cell.value = normal_count
            normal_cell.border = self.thin_border
            normal_cell.alignment = self.cell_alignment
            
            # 警告
            warning_count = comp_data.get('警告', 0)
            warning_cell = ws.cell(row=current_row, column=3)
            warning_cell.value = warning_count
            warning_cell.border = self.thin_border
            warning_cell.alignment = self.cell_alignment
            
            # 错误
            error_count = comp_data.get('错误', 0) + comp_data.get('检查失败', 0)
            error_cell = ws.cell(row=current_row, column=4)
            error_cell.value = error_count
            error_cell.border = self.thin_border
            error_cell.alignment = self.cell_alignment
            
            # 未知
            unknown_count = comp_data.get('未知', 0)
            unknown_cell = ws.cell(row=current_row, column=5)
            unknown_cell.value = unknown_count
            unknown_cell.border = self.thin_border
            unknown_cell.alignment = self.cell_alignment
            
            current_row += 1
        
        # 调整列宽
        ws.column_dimensions['A'].width = 20
        ws.column_dimensions['B'].width = 20
        ws.column_dimensions['C'].width = 15
        ws.column_dimensions['D'].width = 15
        ws.column_dimensions['E'].width = 15
    
    def _create_detail_sheet(self, wb: Workbook, results: List[ServerInspectionResult]):
        """
        创建详细信息工作表 - 每台服务器一行
        
        Args:
            wb: 工作簿
            results: 巡检结果列表
        """
        ws = wb.create_sheet("详细巡检结果")
        
        # 定义表头
        headers = [
            "序号", "服务器IP", "服务器名称", "连接状态",
            "整体状态", "电源状态", "硬盘状态",
            "CPU状态", "内存状态", "风扇状态",
            "巡检时间", "备注"
        ]
        
        # 写入表头
        for col, header in enumerate(headers, start=1):
            cell = ws.cell(row=1, column=col)
            cell.value = header
            cell.font = self.header_font
            cell.fill = self.header_fill
            cell.alignment = self.header_alignment
            cell.border = self.thin_border
        
        # 写入数据
        for row_idx, result in enumerate(results, start=2):
            seq_num = row_idx - 1
            
            # 序号
            ws.cell(row=row_idx, column=1).value = seq_num
            ws.cell(row=row_idx, column=1).border = self.thin_border
            ws.cell(row=row_idx, column=1).alignment = self.cell_alignment
            
            # 服务器IP
            ws.cell(row=row_idx, column=2).value = result.server_ip
            ws.cell(row=row_idx, column=2).border = self.thin_border
            ws.cell(row=row_idx, column=2).alignment = self.left_alignment
            
            # 服务器名称
            ws.cell(row=row_idx, column=3).value = result.server_name
            ws.cell(row=row_idx, column=3).border = self.thin_border
            ws.cell(row=row_idx, column=3).alignment = self.left_alignment
            
            # 连接状态
            connect_cell = ws.cell(row=row_idx, column=4)
            if result.connect_status:
                connect_cell.value = "成功"
                self._apply_status_style(connect_cell, CheckStatus.NORMAL)
            else:
                connect_cell.value = "失败"
                self._apply_status_style(connect_cell, CheckStatus.ERROR)
            
            # 整体状态
            overall_cell = ws.cell(row=row_idx, column=5)
            overall_cell.value = result.overall_status.value
            self._apply_status_style(overall_cell, result.overall_status)
            
            # 各组件状态
            component_statuses = [
                (6, result.power_status),
                (7, result.disk_status),
                (8, result.cpu_status),
                (9, result.memory_status),
                (10, result.fan_status)
            ]
            
            for col, status in component_statuses:
                cell = ws.cell(row=row_idx, column=col)
                cell.value = status.value
                self._apply_status_style(cell, status)
            
            # 巡检时间
            ws.cell(row=row_idx, column=11).value = result.inspection_time.strftime("%Y-%m-%d %H:%M:%S")
            ws.cell(row=row_idx, column=11).border = self.thin_border
            ws.cell(row=row_idx, column=11).alignment = self.cell_alignment
            
            # 备注（收集错误信息）
            remarks = []
            if result.connect_error:
                remarks.append(f"连接错误: {result.connect_error}")
            if result.power_error:
                remarks.append(f"电源检查: {result.power_error}")
            if result.disk_error:
                remarks.append(f"硬盘检查: {result.disk_error}")
            if result.cpu_error:
                remarks.append(f"CPU检查: {result.cpu_error}")
            if result.memory_error:
                remarks.append(f"内存检查: {result.memory_error}")
            if result.fan_error:
                remarks.append(f"风扇检查: {result.fan_error}")
            
            remarks_cell = ws.cell(row=row_idx, column=12)
            remarks_cell.value = "; ".join(remarks) if remarks else ""
            remarks_cell.border = self.thin_border
            remarks_cell.alignment = self.left_alignment
        
        # 冻结首行
        ws.freeze_panes = 'A2'
        
        # 调整列宽
        column_widths = {
            'A': 6,   # 序号
            'B': 18,  # 服务器IP
            'C': 20,  # 服务器名称
            'D': 10,  # 连接状态
            'E': 10,  # 整体状态
            'F': 10,  # 电源状态
            'G': 10,  # 硬盘状态
            'H': 10,  # CPU状态
            'I': 10,  # 内存状态
            'J': 10,  # 风扇状态
            'K': 20,  # 巡检时间
            'L': 50   # 备注
        }
        
        for col, width in column_widths.items():
            ws.column_dimensions[col].width = width
    
    def _create_status_sheets(self, wb: Workbook, results: List[ServerInspectionResult]):
        """
        按状态创建分类工作表
        
        Args:
            wb: 工作簿
            results: 巡检结果列表
        """
        # 按整体状态分组
        status_groups = {
            CheckStatus.NORMAL: [],
            CheckStatus.WARNING: [],
            CheckStatus.ERROR: [],
            CheckStatus.FAILED: [],
            CheckStatus.UNKNOWN: []
        }
        
        for result in results:
            status_groups[result.overall_status].append(result)
        
        # 创建各个状态的工作表
        status_names = {
            CheckStatus.NORMAL: "正常服务器",
            CheckStatus.WARNING: "警告服务器",
            CheckStatus.ERROR: "错误服务器",
            CheckStatus.FAILED: "检查失败服务器",
            CheckStatus.UNKNOWN: "状态未知服务器"
        }
        
        for status, group_results in status_groups.items():
            if not group_results:
                continue
            
            sheet_name = status_names[status]
            ws = wb.create_sheet(sheet_name)
            
            # 标题
            ws.merge_cells('A1:L2')
            title_cell = ws['A1']
            title_cell.value = f"{sheet_name}列表 (共 {len(group_results)} 台)"
            title_cell.font = Font(bold=True, size=16)
            title_cell.alignment = Alignment(horizontal="center", vertical="center")
            
            # 表头
            headers = [
                "序号", "服务器IP", "服务器名称", "连接状态",
                "整体状态", "电源状态", "硬盘状态",
                "CPU状态", "内存状态", "风扇状态",
                "巡检时间", "备注"
            ]
            
            for col, header in enumerate(headers, start=1):
                cell = ws.cell(row=4, column=col)
                cell.value = header
                cell.font = self.header_font
                cell.fill = self.header_fill
                cell.alignment = self.header_alignment
                cell.border = self.thin_border
            
            # 写入数据
            for row_idx, result in enumerate(group_results, start=5):
                seq_num = row_idx - 4
                
                ws.cell(row=row_idx, column=1).value = seq_num
                ws.cell(row=row_idx, column=1).border = self.thin_border
                ws.cell(row=row_idx, column=1).alignment = self.cell_alignment
                
                ws.cell(row=row_idx, column=2).value = result.server_ip
                ws.cell(row=row_idx, column=2).border = self.thin_border
                ws.cell(row=row_idx, column=2).alignment = self.left_alignment
                
                ws.cell(row=row_idx, column=3).value = result.server_name
                ws.cell(row=row_idx, column=3).border = self.thin_border
                ws.cell(row=row_idx, column=3).alignment = self.left_alignment
                
                # 连接状态
                connect_cell = ws.cell(row=row_idx, column=4)
                connect_cell.value = "成功" if result.connect_status else "失败"
                connect_status = CheckStatus.NORMAL if result.connect_status else CheckStatus.ERROR
                self._apply_status_style(connect_cell, connect_status)
                
                # 整体状态
                overall_cell = ws.cell(row=row_idx, column=5)
                overall_cell.value = result.overall_status.value
                self._apply_status_style(overall_cell, result.overall_status)
                
                # 各组件状态
                component_statuses = [
                    (6, result.power_status),
                    (7, result.disk_status),
                    (8, result.cpu_status),
                    (9, result.memory_status),
                    (10, result.fan_status)
                ]
                
                for col, comp_status in component_statuses:
                    cell = ws.cell(row=row_idx, column=col)
                    cell.value = comp_status.value
                    self._apply_status_style(cell, comp_status)
                
                # 巡检时间
                ws.cell(row=row_idx, column=11).value = result.inspection_time.strftime("%Y-%m-%d %H:%M:%S")
                ws.cell(row=row_idx, column=11).border = self.thin_border
                ws.cell(row=row_idx, column=11).alignment = self.cell_alignment
                
                # 备注
                remarks = []
                if result.connect_error:
                    remarks.append(f"连接: {result.connect_error}")
                if result.power_error:
                    remarks.append(f"电源: {result.power_error}")
                if result.disk_error:
                    remarks.append(f"硬盘: {result.disk_error}")
                if result.cpu_error:
                    remarks.append(f"CPU: {result.cpu_error}")
                if result.memory_error:
                    remarks.append(f"内存: {result.memory_error}")
                if result.fan_error:
                    remarks.append(f"风扇: {result.fan_error}")
                
                ws.cell(row=row_idx, column=12).value = "; ".join(remarks) if remarks else ""
                ws.cell(row=row_idx, column=12).border = self.thin_border
                ws.cell(row=row_idx, column=12).alignment = self.left_alignment
            
            # 冻结表头
            ws.freeze_panes = 'A5'
            
            # 调整列宽
            column_widths = {
                'A': 6, 'B': 18, 'C': 20, 'D': 10, 'E': 10,
                'F': 10, 'G': 10, 'H': 10, 'I': 10, 'J': 10,
                'K': 20, 'L': 50
            }
            
            for col, width in column_widths.items():
                ws.column_dimensions[col].width = width
