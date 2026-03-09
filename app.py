# Copyright 2026 Google LLC
# Licensed under the Apache License, Version 2.0 (the "License");

import os
import logging
import uuid
import vertexai
import markdown
from flask import Flask, render_template, redirect, url_for, session
from flask_bootstrap import Bootstrap5
from flask_wtf import FlaskForm, CSRFProtect
from flask_wtf.file import FileField, FileRequired, FileAllowed
from wtforms.fields import SubmitField, TextAreaField
from vertexai.generative_models import GenerativeModel, GenerationConfig
# FIXED: Using the community loader required by current environments
from langchain_community.document_loaders import PyPDFLoader 

logging.basicConfig(level=logging.DEBUG)

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev-secret-key")

# Bootstrap configuration
app.config["BOOTSTRAP_BTN_STYLE"] = "primary"
app.config["BOOTSTRAP_BTN_SIZE"] = "sm"

bootstrap = Bootstrap5(app)
csrf = CSRFProtect(app)

class UploadForm(FlaskForm):
    """A basic form to upload a file and take a text prompt."""
    pdf_file = FileField(
        validators=[
            FileRequired(),
            FileAllowed(["pdf"], "Please select a PDF."),
        ],
        label="Select a PDF",
    )
    text_input = TextAreaField(label="Instructions", default="Summarize the PDF.")
    submit = SubmitField()

# Initialize Vertex AI
# We use a fallback to ensure initialization doesn't crash the app
PROJECT_ID = os.environ.get("PROJECT_ID")
vertexai.init(project=PROJECT_ID, location="us-central1")

# Using gemini-1.5-flash for better performance and context handling
model = GenerativeModel("gemini-1.5-flash")

generation_config = GenerationConfig(
    temperature=0.3,
    top_p=0.6,
    candidate_count=1,
    max_output_tokens=4096,
)

@app.route("/", methods=["GET", "POST"])
def index():
    """Route to display the input form and query the LLM."""
    form = UploadForm()
    if form.validate_on_submit():
        pdf_temp_filename = f"{uuid.uuid4()}.pdf"
        form.pdf_file.data.save(pdf_temp_filename)
        
        try:
            loader = PyPDFLoader(pdf_temp_filename)
            pages = loader.load_and_split()
            combined_text = "\n\n".join([p.page_content for p in pages])
            word_count = len(combined_text.split())
            
            logging.debug(f"Processing {len(pages)} pages, word count: {word_count}")

            if word_count < 18500:
                prompt = f"{form.text_input.data} Use information from the PDF to respond.\n\nPDF:\n{combined_text}"
                response = model.generate_content(prompt, generation_config=generation_config)
                response_text = response.text.replace("•", "  *")
            else:
                response_text = "This text is too long for this application."
            
            session["markdown_response"] = markdown.markdown(response_text)
            
        except Exception as e:
            logging.error(f"Error processing PDF: {e}")
            session["markdown_response"] = "Error processing your request."
        finally:
            if os.path.exists(pdf_temp_filename):
                os.remove(pdf_temp_filename)
                
        return redirect(url_for("pdf_results"))

    return render_template("index.html", upload_form=form)

@app.route("/pdf_results")
def pdf_results():
    """Route to display results."""
    return render_template(
        "pdf_results.html", response_text=session.get("markdown_response", "")
    )

# CRITICAL: This exact block is what keeps the container from exiting
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(debug=False, host="0.0.0.0", port=port)