from reportlab.pdfgen import canvas
from io import BytesIO

buffer = BytesIO()
c = canvas.Canvas(buffer)
c.drawString(100, 750, "Honest RAG Test Document")
c.drawString(100, 730, "This is a test PDF for the retrieval system.")
c.drawString(100, 710, "It contains information about machine learning and AI engineering.")
c.drawString(100, 690, "The system should retrieve relevant chunks based on queries.")
c.showPage()
c.save()
buffer.seek(0)

with open("test.pdf", "wb") as f:
    f.write(buffer.getvalue())
print("✅ test.pdf created")