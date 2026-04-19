"""
IP异常检测报告生成器 - 生成异常IP地址的Excel报告
"""

import os
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
from openpyxl.utils import get_column_letter

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.ip_validator import IPValidationResult

logger = logging.getLogger(__name__)


class IPReportGenerator:
    """IP异常检测报告生成器"""
    
    # 颜色定义
    HEADER_COLOR = "3366CC"  # 蓝色
    HEADER_FONT_COLOR = "FFFFFF"  # 白色
    ABNORMAL_COLOR = "FF4444"    # 红色（异常）
    NORMAL_COLOR = "00C851"       # 绿色（正常）
    WARNING_COLOR = "FFBB33"      # 橙色（格式错误）
    
    def __init__(self, output_dir: str = "./reports"):
        """
        初始化报告生成器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        self._ensure_output_dir()
        
        # 定义样式
        self.header_font = Font(bold=True, size=12, color=self.HEADER_FONT_COLOR)
        self.header_fill = PatternFill(start_color=self.HEADER_COLOR, end_color=self.HEADER_COLOR, fill_type="solid")
        self.header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        
        self.thin_border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        self.cell_alignment = Alignment(horizontal="center", vertical="center")
        self.left_alignment = Alignment(horizontal="left", vertical="center")
        
        # 状态填充样式
        self.abnormal_fill = PatternFill(start_color=self.ABNORMAL_COLOR, end_color=self.ABNORMAL_COLOR, fill_type="solid")
        self.normal_fill = PatternFill(start_color=self.NORMAL_COLOR, end_color=self.NORMAL_COLOR, fill_type="solid")
        self.warning_fill = PatternFill(start_color=self.WARNING_COLOR, end_color=self.WARNING_COLOR, fill_type="solid")
        
        self.white_font = Font(color="FFFFFF", bold=True)
        self.black_font = Font(color="000000", bold=True)
    
    def _ensure_output_dir(self):
        """确保输出目录存在"""
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            logger.info(f"创建输出目录: {self.output_dir}")
    
    def _generate_filename(self, prefix: str = "异常IP检测") -> str:
        """
        生成文件名（时间-记录格式）
        
        Args:
            prefix: 文件名前缀
            
        Returns:
            str: 生成的文件名
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{timestamp}-{prefix}.xlsx"
    
    def generate_report(self,
                     validation_results: List[IPValidationResult],
                     statistics: Dict[str, Any],
                     filename: Optional[str] = None) -> str:
        """
        生成完整的异常IP检测报告
        
        Args:
            validation_results: IP验证结果列表
            statistics: 统计信息
            filename: 输出文件名（可选）
            
        Returns:
            str: 生成的文件路径
        """
        if filename is None:
            filename = self._generate_filename("异常IP检测")
        
        filepath = os.path.join(self.output_dir, filename)
        
        logger.info(f"正在生成异常IP检测报告: {filepath}")
        
        # 创建工作簿
        wb = Workbook()
        
        # 创建摘要工作表
        self._create_summary_sheet(wb, statistics, validation_results)
        
        # 创建异常IP列表工作表
        self._create_abnormal_ip_sheet(wb, validation_results)
        
        # 创建格式错误列表工作表
        self._create_format_error_sheet(wb, validation_results)
        
        # 创建全部IP列表工作表
        self._create_all_ip_sheet(wb, validation_results)
        
        # 保存工作簿
        wb.save(filepath)
        
        logger.info(f"异常IP检测报告已生成: {filepath}")
        
        return filepath
    
    def _create_summary_sheet(self, wb: Workbook, statistics: Dict[str, Any], 
                              validation_results: List[IPValidationResult]):
        """
        创建摘要工作表
        
        Args:
            wb: 工作簿
            statistics: 统计信息
            validation_results: 验证结果列表
        """
        ws = wb.active
        ws.title = "检测摘要"
        
        # 标题
        ws.merge_cells('A1:D2')
        title_cell = ws['A1']
        title_cell.value = "异常IP地址检测报告"
        title_cell.font = Font(bold=True, size=20, color=self.HEADER_COLOR)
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
            ("总IP数量", statistics.get('total_ips', 0)),
            ("有效格式数量", statistics.get('valid_format_count', 0)),
            ("格式错误数量", statistics.get('format_error_count', 0)),
            ("正常IP数量", statistics.get('normal_count', 0)),
            ("异常IP数量", statistics.get('abnormal_count', 0)),
            ("异常比例", f"{statistics.get('abnormal_percentage', 0):.2f}%")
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
        ws.merge_cells(f'A{current_row}:C{current_row}')
        status_title = ws[f'A{current_row}']
        status_title.value = "IP地址状态分布"
        status_title.font = Font(bold=True, size=14)
        current_row += 1
        
        # 表头
        headers = ["状态", "数量", "占比"]
        for col, header in enumerate(headers, start=1):
            cell = ws.cell(row=current_row, column=col)
            cell.value = header
            cell.font = self.header_font
            cell.fill = self.header_fill
            cell.alignment = self.header_alignment
            cell.border = self.thin_border
        
        current_row += 1
        
        total = statistics.get('total_ips', 0)
        
        # 正常IP
        normal_count = statistics.get('normal_count', 0)
        ws.cell(row=current_row, column=1).value = "正常IP"
        ws.cell(row=current_row, column=1).border = self.thin_border
        ws.cell(row=current_row, column=1).fill = self.normal_fill
        ws.cell(row=current_row, column=1).font = self.white_font
        ws.cell(row=current_row, column=1).alignment = self.cell_alignment
        
        ws.cell(row=current_row, column=2).value = normal_count
        ws.cell(row=current_row, column=2).border = self.thin_border
        ws.cell(row=current_row, column=2).alignment = self.cell_alignment
        
        normal_pct = (normal_count / total * 100) if total > 0 else 0
        ws.cell(row=current_row, column=3).value = f"{normal_pct:.2f}%"
        ws.cell(row=current_row, column=3).border = self.thin_border
        ws.cell(row=current_row, column=3).alignment = self.cell_alignment
        current_row += 1
        
        # 异常IP
        abnormal_count = statistics.get('abnormal_count', 0)
        ws.cell(row=current_row, column=1).value = "异常IP"
        ws.cell(row=current_row, column=1).border = self.thin_border
        ws.cell(row=current_row, column=1).fill = self.abnormal_fill
        ws.cell(row=current_row, column=1).font = self.white_font
        ws.cell(row=current_row, column=1).alignment = self.cell_alignment
        
        ws.cell(row=current_row, column=2).value = abnormal_count
        ws.cell(row=current_row, column=2).border = self.thin_border
        ws.cell(row=current_row, column=2).alignment = self.cell_alignment
        
        abnormal_pct = (abnormal_count / total * 100) if total > 0 else 0
        ws.cell(row=current_row, column=3).value = f"{abnormal_pct:.2f}%"
        ws.cell(row=current_row, column=3).border = self.thin_border
        ws.cell(row=current_row, column=3).alignment = self.cell_alignment
        current_row += 1
        
        # 格式错误
        format_error_count = statistics.get('format_error_count', 0)
        if format_error_count > 0:
            ws.cell(row=current_row, column=1).value = "格式错误"
            ws.cell(row=current_row, column=1).border = self.thin_border
            ws.cell(row=current_row, column=1).fill = self.warning_fill
            ws.cell(row=current_row, column=1).font = self.black_font
            ws.cell(row=current_row, column=1).alignment = self.cell_alignment
            
            ws.cell(row=current_row, column=2).value = format_error_count
            ws.cell(row=current_row, column=2).border = self.thin_border
            ws.cell(row=current_row, column=2).alignment = self.cell_alignment
            
            format_pct = (format_error_count / total * 100) if total > 0 else 0
            ws.cell(row=current_row, column=3).value = f"{format_pct:.2f}%"
            ws.cell(row=current_row, column=3).border = self.thin_border
            ws.cell(row=current_row, column=3).alignment = self.cell_alignment
        
        current_row += 2
        
        # 异常八位组分布
        octet_dist = statistics.get('octet_abnormal_distribution', {})
        if octet_dist and any(octet_dist.values()):
            ws.merge_cells(f'A{current_row}:E{current_row}')
            octet_title = ws[f'A{current_row}']
            octet_title.value = "异常八位组分布"
            octet_title.font = Font(bold=True, size=14)
            current_row += 1
            
            # 表头
            octet_headers = ["第1位", "第2位", "第3位", "第4位"]
            for col, header in enumerate(octet_headers, start=1):
                cell = ws.cell(row=current_row, column=col)
                cell.value = header
                cell.font = self.header_font
                cell.fill = self.header_fill
                cell.alignment = self.header_alignment
                cell.border = self.thin_border
            
            current_row += 1
            
            for col in range(1, 5):
                count = octet_dist.get(col, 0)
                cell = ws.cell(row=current_row, column=col)
                cell.value = count
                cell.border = self.thin_border
                cell.alignment = self.cell_alignment
                
                if count > 0:
                    cell.fill = self.abnormal_fill
                    cell.font = self.white_font
        
        # 调整列宽
        ws.column_dimensions['A'].width = 20
        ws.column_dimensions['B'].width = 20
        ws.column_dimensions['C'].width = 15
        ws.column_dimensions['D'].width = 15
        ws.column_dimensions['E'].width = 15
    
    def _create_abnormal_ip_sheet(self, wb: Workbook, validation_results: List[IPValidationResult]):
        """
        创建异常IP列表工作表
        
        Args:
            wb: 工作簿
            validation_results: 验证结果列表
        """
        abnormal_results = [r for r in validation_results if r.is_abnormal]
        
        if not abnormal_results:
            return
        
        ws = wb.create_sheet("异常IP列表")
        
        # 标题
        ws.merge_cells('A1:E2')
        title_cell = ws['A1']
        title_cell.value = f"异常IP地址列表 (共 {len(abnormal_results)} 个)"
        title_cell.font = Font(bold=True, size=16)
        title_cell.alignment = Alignment(horizontal="center", vertical="center")
        
        # 表头
        headers = ["序号", "行号", "IP地址", "异常八位组", "异常原因"]
        
        for col, header in enumerate(headers, start=1):
            cell = ws.cell(row=4, column=col)
            cell.value = header
            cell.font = self.header_font
            cell.fill = self.header_fill
            cell.alignment = self.header_alignment
            cell.border = self.thin_border
        
        # 写入数据
        for row_idx, result in enumerate(abnormal_results, start=5):
            seq_num = row_idx - 4
            
            # 序号
            ws.cell(row=row_idx, column=1).value = seq_num
            ws.cell(row=row_idx, column=1).border = self.thin_border
            ws.cell(row=row_idx, column=1).alignment = self.cell_alignment
            
            # 行号
            ws.cell(row=row_idx, column=2).value = result.line_number
            ws.cell(row=row_idx, column=2).border = self.thin_border
            ws.cell(row=row_idx, column=2).alignment = self.cell_alignment
            
            # IP地址
            ip_cell = ws.cell(row=row_idx, column=3)
            ip_cell.value = result.ip_address
            ip_cell.border = self.thin_border
            ip_cell.fill = self.abnormal_fill
            ip_cell.font = self.white_font
            ip_cell.alignment = self.left_alignment
            
            # 异常八位组
            octet_str = ", ".join([f"第{idx}位({octet})" for idx, octet in result.abnormal_octets])
            ws.cell(row=row_idx, column=4).value = octet_str
            ws.cell(row=row_idx, column=4).border = self.thin_border
            ws.cell(row=row_idx, column=4).alignment = self.left_alignment
            
            # 异常原因
            ws.cell(row=row_idx, column=5).value = result.abnormal_reason
            ws.cell(row=row_idx, column=5).border = self.thin_border
            ws.cell(row=row_idx, column=5).alignment = self.left_alignment
        
        # 冻结表头
        ws.freeze_panes = 'A5'
        
        # 调整列宽
        ws.column_dimensions['A'].width = 8
        ws.column_dimensions['B'].width = 8
        ws.column_dimensions['C'].width = 18
        ws.column_dimensions['D'].width = 25
        ws.column_dimensions['E'].width = 40
    
    def _create_format_error_sheet(self, wb: Workbook, validation_results: List[IPValidationResult]):
        """
        创建格式错误列表工作表
        
        Args:
            wb: 工作簿
            validation_results: 验证结果列表
        """
        format_errors = [r for r in validation_results if not r.is_valid_format]
        
        if not format_errors:
            return
        
        ws = wb.create_sheet("格式错误列表")
        
        # 标题
        ws.merge_cells('A1:D2')
        title_cell = ws['A1']
        title_cell.value = f"格式错误IP列表 (共 {len(format_errors)} 个)"
        title_cell.font = Font(bold=True, size=16)
        title_cell.alignment = Alignment(horizontal="center", vertical="center")
        
        # 表头
        headers = ["序号", "行号", "原始内容", "错误原因"]
        
        for col, header in enumerate(headers, start=1):
            cell = ws.cell(row=4, column=col)
            cell.value = header
            cell.font = self.header_font
            cell.fill = self.header_fill
            cell.alignment = self.header_alignment
            cell.border = self.thin_border
        
        # 写入数据
        for row_idx, result in enumerate(format_errors, start=5):
            seq_num = row_idx - 4
            
            # 序号
            ws.cell(row=row_idx, column=1).value = seq_num
            ws.cell(row=row_idx, column=1).border = self.thin_border
            ws.cell(row=row_idx, column=1).alignment = self.cell_alignment
            
            # 行号
            ws.cell(row=row_idx, column=2).value = result.line_number
            ws.cell(row=row_idx, column=2).border = self.thin_border
            ws.cell(row=row_idx, column=2).alignment = self.cell_alignment
            
            # 原始内容
            content_cell = ws.cell(row=row_idx, column=3)
            content_cell.value = result.ip_address
            content_cell.border = self.thin_border
            content_cell.fill = self.warning_fill
            content_cell.font = self.black_font
            content_cell.alignment = self.left_alignment
            
            # 错误原因
            ws.cell(row=row_idx, column=4).value = result.format_error
            ws.cell(row=row_idx, column=4).border = self.thin_border
            ws.cell(row=row_idx, column=4).alignment = self.left_alignment
        
        # 冻结表头
        ws.freeze_panes = 'A5'
        
        # 调整列宽
        ws.column_dimensions['A'].width = 8
        ws.column_dimensions['B'].width = 8
        ws.column_dimensions['C'].width = 25
        ws.column_dimensions['D'].width = 40
    
    def _create_all_ip_sheet(self, wb: Workbook, validation_results: List[IPValidationResult]):
        """
        创建全部IP列表工作表
        
        Args:
            wb: 工作簿
            validation_results: 验证结果列表
        """
        ws = wb.create_sheet("全部IP列表")
        
        # 标题
        ws.merge_cells('A1:F2')
        title_cell = ws['A1']
        title_cell.value = f"全部IP地址列表 (共 {len(validation_results)} 个)"
        title_cell.font = Font(bold=True, size=16)
        title_cell.alignment = Alignment(horizontal="center", vertical="center")
        
        # 表头
        headers = ["序号", "行号", "IP地址", "状态", "第1位", "第2位", "第3位", "第4位", "备注"]
        
        for col, header in enumerate(headers, start=1):
            cell = ws.cell(row=4, column=col)
            cell.value = header
            cell.font = self.header_font
            cell.fill = self.header_fill
            cell.alignment = self.header_alignment
            cell.border = self.thin_border
        
        # 写入数据
        for row_idx, result in enumerate(validation_results, start=5):
            seq_num = row_idx - 4
            
            # 序号
            ws.cell(row=row_idx, column=1).value = seq_num
            ws.cell(row=row_idx, column=1).border = self.thin_border
            ws.cell(row=row_idx, column=1).alignment = self.cell_alignment
            
            # 行号
            ws.cell(row=row_idx, column=2).value = result.line_number
            ws.cell(row=row_idx, column=2).border = self.thin_border
            ws.cell(row=row_idx, column=2).alignment = self.cell_alignment
            
            # IP地址
            ws.cell(row=row_idx, column=3).value = result.ip_address
            ws.cell(row=row_idx, column=3).border = self.thin_border
            ws.cell(row=row_idx, column=3).alignment = self.left_alignment
            
            # 状态
            status_cell = ws.cell(row=row_idx, column=4)
            if not result.is_valid_format:
                status_cell.value = "格式错误"
                status_cell.fill = self.warning_fill
                status_cell.font = self.black_font
            elif result.is_abnormal:
                status_cell.value = "异常"
                status_cell.fill = self.abnormal_fill
                status_cell.font = self.white_font
            else:
                status_cell.value = "正常"
                status_cell.fill = self.normal_fill
                status_cell.font = self.white_font
            status_cell.border = self.thin_border
            status_cell.alignment = self.cell_alignment
            
            # 八位组
            octets = result.octets if result.octets else [0, 0, 0, 0]
            for col_offset, octet in enumerate(octets, start=5):
                octet_cell = ws.cell(row=row_idx, column=col_offset)
                octet_cell.value = octet
                octet_cell.border = self.thin_border
                octet_cell.alignment = self.cell_alignment
                
                # 标记异常的八位组
                if result.is_abnormal:
                    for idx, abnormal_val in result.abnormal_octets:
                    if idx == col_offset - 4:  # 第1位对应col=5，即offset=5，所以idx=1对应col=5
                        octet_cell.fill = self.abnormal_fill
                        octet_cell.font = self.white_font
                        break
            
            # 备注
            remark = ""
            if not result.is_valid_format:
                remark = result.format_error
            elif result.is_abnormal:
                remark = result.abnormal_reason
            
            ws.cell(row=row_idx, column=9).value = remark
            ws.cell(row=row_idx, column=9).border = self.thin_border
            ws.cell(row=row_idx, column=9).alignment = self.left_alignment
        
        # 冻结表头
        ws.freeze_panes = 'A5'
        
        # 调整列宽
        ws.column_dimensions['A'].width = 8
        ws.column_dimensions['B'].width = 8
        ws.column_dimensions['C'].width = 18
        ws.column_dimensions['D'].width = 10
        ws.column_dimensions['E'].width = 10
        ws.column_dimensions['F'].width = 10
        ws.column_dimensions['G'].width = 10
        ws.column_dimensions['H'].width = 10
        ws.column_dimensions['I'].width = 40
