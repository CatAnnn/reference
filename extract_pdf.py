import PyPDF2

reader = PyPDF2.PdfReader(r'f:\DHU_Postgraduate\paper\reference\SecFedSA_A_Secure_Differential-Privacy-Based_Federated_Learning_Approach_for_Smart_CyberPhysical_Grid_Stability_Assessment.pdf')
for i in range(min(11, len(reader.pages))):
    text = reader.pages[i].extract_text()
    print(f'=== PAGE {i+1} ===')
    print(text[:4000] if text else 'No text extracted')
    print()
