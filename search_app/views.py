import os
import time
import uuid
from django.conf import settings
from django.shortcuts import redirect, render
from .search_engine import DynamicSearchIndex


def index_view(request):
    uploaded_files = request.session.get("uploaded_files", [])
    results = None
    query = ""
    use_rerank = True
    search_time = None
    warnings = {}
    error = None

    if request.method == "POST":
        action = request.POST.get("action")

        if action == "delete_file":
            file_id = request.POST.get("file_id")
            remaining = []
            for item in uploaded_files:
                if item["id"] == file_id:
                    if os.path.exists(item["path"]):
                        os.remove(item["path"])
                else:
                    remaining.append(item)
            request.session["uploaded_files"] = remaining
            return redirect("index")

        elif action == "search":
            query = request.POST.get("query", "").strip()
            use_rerank = request.POST.get("use_rerank") == "on"

            files = request.FILES.getlist("pdf_files")
            if files:
                os.makedirs(settings.MEDIA_ROOT, exist_ok=True)
                for f in files:
                    if not f.name.lower().endswith(".pdf"):
                        continue
                    file_id = str(uuid.uuid4())[:8]
                    saved_name = f"{file_id}_{f.name}"
                    full_path = os.path.join(settings.MEDIA_ROOT, saved_name)

                    with open(full_path, "wb+") as destination:
                        for chunk in f.chunks():
                            destination.write(chunk)

                    uploaded_files.append({
                        "id": file_id,
                        "name": f.name,
                        "path": full_path,
                        "size_mb": round(f.size / (1024 * 1024), 2),
                    })
                request.session["uploaded_files"] = uploaded_files

            if not uploaded_files:
                error = "Iltimos, avval kamida bitta PDF hujjat yuklang."
            elif not query:
                error = "Iltimos, qidirish uchun so'z yoki ibora kiriting."
            else:
                t0 = time.perf_counter()
                index = DynamicSearchIndex(use_rerank=use_rerank)
                warnings = index.build(uploaded_files)
                results = index.search(query)
                search_time = round(time.perf_counter() - t0, 2)

    context = {
        "uploaded_files": uploaded_files,
        "results": results,
        "query": query,
        "use_rerank": use_rerank,
        "search_time": search_time,
        "warnings": warnings,
        "error": error,
    }
    return render(request, "index.html", context)