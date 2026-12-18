import base64
import io
import math
from contextlib import contextmanager
from datetime import datetime

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from src.images import decode_rgb


@contextmanager
def _page():
    # No global pyplot figure manager or interactive raster canvas.
    figure = Figure(figsize=(8.27, 11.69), dpi=300)
    try:
        yield figure
    finally:
        figure.clear()


def _add_image(fig, encoded, left, title):
    if not encoded:
        return
    data = base64.b64decode(encoded.split(",", 1)[-1], validate=True)
    with decode_rgb(io.BytesIO(data)) as image:
        image.thumbnail((768, 768))
        axes = fig.add_axes([left, 0.47, 0.40, 0.19])
        axes.imshow(image)
        axes.axis("off")
        axes.set_title(title, fontsize=8, weight="bold", pad=4)


def generate_clinical_pdf(report_data: dict) -> bytes:
    """
    Generates an official A4 Clinical Diagnostic Assessment PDF Report
    using matplotlib's vector PDF engine and returns the raw PDF bytes.
    """
    pdf_buffer = io.BytesIO()
    
    report_id = report_data.get("report_id", "TR-AI-" + datetime.now().strftime("%Y%m%d%H%M"))
    timestamp = report_data.get("timestamp", datetime.now().strftime("%B %d, %Y - %I:%M %p"))
    patient = report_data.get("patient", {})
    patient_name = patient.get("name", "Anonymous Patient")
    patient_age = str(patient.get("age", "--"))
    patient_gender = patient.get("gender", "--")
    
    finding = report_data.get("finding")
    confidence = float(report_data.get("confidence", -1)) * 100
    if not finding or not 0 <= confidence <= 100:
        raise ValueError("A finding and valid confidence are required")
    is_high_risk = bool(report_data.get("is_high_risk", False))
    plain_explanation = report_data.get("explanation", "Automated diagnostic assessment.")
    action = report_data.get("action", "Follow routine clinical protocols.")
    probabilities = report_data.get("probabilities", [])

    with PdfPages(pdf_buffer) as pdf, _page() as fig:
        fig.patch.set_facecolor('#FFFFFF')
        
        # 1. Header Banner
        fig.text(0.08, 0.94, "TwachaRakshak AI", fontsize=20, weight='bold', color='#111827')
        fig.text(0.38, 0.945, "CLINICAL DECISION-SUPPORT SYSTEM", fontsize=9, weight='bold', color='#2563EB')
        fig.text(0.08, 0.915, "Dermatological AI Diagnostic Assessment & Saliency Report", fontsize=10, color='#6B7280')
        
        fig.text(0.72, 0.94, f"DOC ID: {report_id}", fontsize=10, weight='bold', color='#111827')
        fig.text(0.72, 0.92, f"Date: {timestamp}", fontsize=8.5, color='#6B7280')
        fig.text(0.72, 0.898, "AI prediction for clinical review", fontsize=8, weight='bold', color='#059669')

        # Divider line
        line = Line2D([0.08, 0.92], [0.885, 0.885], color='#111827', linewidth=1.5, figure=fig)
        fig.lines.append(line)

        # 2. Patient Demographics Box
        rect_demo = Rectangle((0.08, 0.815), 0.84, 0.055, facecolor='#F9FAFB', edgecolor='#E5E7EB', linewidth=1, transform=fig.transFigure)
        fig.patches.append(rect_demo)
        
        fig.text(0.10, 0.852, "PATIENT NAME", fontsize=7.5, weight='bold', color='#6B7280')
        fig.text(0.10, 0.828, patient_name, fontsize=10, weight='bold', color='#111827')

        fig.text(0.35, 0.852, "AGE / GENDER", fontsize=7.5, weight='bold', color='#6B7280')
        fig.text(0.35, 0.828, f"{patient_age} Yrs / {patient_gender}", fontsize=10, weight='bold', color='#111827')

        fig.text(0.60, 0.852, "EXAMINATION", fontsize=7.5, weight='bold', color='#6B7280')
        fig.text(0.60, 0.828, "Dermoscopy", fontsize=10, weight='bold', color='#2563EB')

        fig.text(0.80, 0.852, "MODEL", fontsize=7.5, weight='bold', color='#6B7280')
        fig.text(0.80, 0.828, "EfficientNet-B3", fontsize=10, weight='bold', color='#111827')

        # 3. Primary Finding Card
        box_color = '#FEF2F2' if is_high_risk else '#EFF6FF'
        border_color = '#FCA5A5' if is_high_risk else '#BFDBFE'
        rect_finding = Rectangle((0.08, 0.70), 0.84, 0.095, facecolor=box_color, edgecolor=border_color, linewidth=1.5, transform=fig.transFigure)
        fig.patches.append(rect_finding)

        finding_header_color = '#991B1B' if is_high_risk else '#1E40AF'
        fig.text(0.10, 0.775, "PRIMARY DIAGNOSTIC FINDING", fontsize=8, weight='bold', color=finding_header_color)
        fig.text(0.10, 0.745, finding, fontsize=16, weight='bold', color='#111827')
        fig.text(0.10, 0.715, plain_explanation, fontsize=9, color='#4B5563')

        score_color = '#DC2626' if is_high_risk else '#2563EB'
        fig.text(0.76, 0.745, f"{confidence:.1f}%", fontsize=22, weight='bold', color=score_color)
        risk_label = "HIGH RISK CONDITION" if is_high_risk else "LOW RISK / BENIGN"
        fig.text(0.74, 0.718, risk_label, fontsize=7.5, weight='bold', color=score_color)

        # 4. Images Section (Specimen + Heatmap)
        fig.text(0.08, 0.67, "VISUAL EVIDENCE & NEURAL SPATIAL ATTENTION", fontsize=8.5, weight='bold', color='#6B7280')

        _add_image(fig, report_data.get("image_base64"), 0.08, "Input Dermoscopic Specimen")
        _add_image(fig, report_data.get("heatmap_base64"), 0.52, "Grad-CAM Saliency Overlay")

        # 5. Differential Probabilities
        fig.text(0.08, 0.44, "9-CLASS DIFFERENTIAL DIAGNOSTIC PROBABILITIES", fontsize=8.5, weight='bold', color='#6B7280')

        if probabilities:
            y_start = 0.415
            for i, p in enumerate(probabilities[:9]):
                code = p.get("code", "")
                name = p.get("name", "")
                pct = float(p.get("pct", 0.0))
                if not math.isfinite(pct) or not 0 <= pct <= 100:
                    raise ValueError("Invalid class percentage")
                y_pos = y_start - (i * 0.020)
                
                fig.text(0.08, y_pos, f"{code:5s}  {name[:32]}", fontsize=8, family='monospace', color='#111827')
                
                # Bar representation
                bar_bg = Rectangle((0.50, y_pos - 0.002), 0.30, 0.012, facecolor='#F3F4F6', edgecolor='none', transform=fig.transFigure)
                bar_fill = Rectangle((0.50, y_pos - 0.002), (pct / 100.0) * 0.30, 0.012, facecolor='#2563EB' if i == 0 else '#94A3B8', edgecolor='none', transform=fig.transFigure)
                fig.patches.append(bar_bg)
                fig.patches.append(bar_fill)
                
                fig.text(0.83, y_pos, f"{pct:5.1f}%", fontsize=8, weight='bold' if i == 0 else 'normal', color='#2563EB' if i == 0 else '#4B5563')

        # 6. Recommendation Box
        rect_rec = Rectangle((0.08, 0.15), 0.84, 0.08, facecolor='#F9FAFB', edgecolor='#E5E7EB', linewidth=1, transform=fig.transFigure)
        fig.patches.append(rect_rec)
        fig.text(0.10, 0.21, "RECOMMENDED CLINICAL ACTION PLAN", fontsize=8, weight='bold', color='#111827')
        fig.text(0.10, 0.185, f"Patient Action: {action}", fontsize=8.5, color='#374151')
        fig.text(0.10, 0.162, "Protocol: Schedule a dermatoscopy review if changes in size, shape, or color occur.", fontsize=8, color='#6B7280')

        # 7. Institutional Footer & Security Line
        line_foot = Line2D([0.08, 0.92], [0.12, 0.12], color='#E5E7EB', linewidth=1, figure=fig)
        fig.lines.append(line_foot)
        fig.text(0.08, 0.095, "TwachaRakshak AI Clinical Diagnostic Decision Support Platform (v2.1)", fontsize=8, weight='bold', color='#6B7280')
        fig.text(0.08, 0.080, "Disclaimer: Automated assessment based on ISIC 2019 benchmarks. Must be validated by a licensed physician.", fontsize=7, color='#9CA3AF')
        fig.text(0.75, 0.080, f"AUTHENTICITY CODE: {report_id}", fontsize=7.5, family='monospace', color='#6B7280')

        pdf.savefig(fig, bbox_inches='tight')

    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()
