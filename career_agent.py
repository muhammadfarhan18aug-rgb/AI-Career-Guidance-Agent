import os
import json
import time
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path

import google.generativeai as genai

MEMORY_DIR = Path("memory")
MEMORY_DIR.mkdir(exist_ok=True)

MODEL = os.getenv("CAREER_AGENT_MODEL", "gemini-1.5-flash")

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("career_agent")


@dataclass
class UserProfile:
    user_id: str
    skills: List[str] = field(default_factory=list)
    interests: List[str] = field(default_factory=list)
    education: str = ""
    experience_years: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "UserProfile":
        return UserProfile(**data)


class MemoryManager:
    def __init__(self, base_dir: Path = MEMORY_DIR):
        self.base_dir = base_dir

    def _path(self, user_id: str) -> Path:
        return self.base_dir / f"{user_id}.json"

    def load(self, user_id: str) -> UserProfile:
        path = self._path(user_id)
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return UserProfile.from_dict(json.load(f))
            except (json.JSONDecodeError, TypeError) as e:
                logger.warning(f"Corrupt memory file for {user_id}, starting fresh: {e}")
        return UserProfile(user_id=user_id)

    def save(self, profile: UserProfile) -> None:
        path = self._path(profile.user_id)
        tmp_path = path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(profile.to_dict(), f, indent=2)
        tmp_path.replace(path)

    def append_history(self, profile: UserProfile, entry: Dict[str, Any]) -> None:
        entry["timestamp"] = datetime.utcnow().isoformat()
        profile.history.append(entry)
        if len(profile.history) > 50:
            profile.history = profile.history[-50:]
        self.save(profile)


class LLMClient:
    def __init__(self, model: str = MODEL, max_retries: int = 3):
        self.model_name = model
        self.max_retries = max_retries

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        last_err = None
        generation_config = {"temperature": 0.4}
        if json_mode:
            generation_config["response_mime_type"] = "application/json"

        model = genai.GenerativeModel(
            model_name=self.model_name,
            system_instruction=system,
            generation_config=generation_config,
        )

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = model.generate_content(user)
                return resp.text
            except Exception as e:
                last_err = e
                logger.warning(f"LLM call failed (attempt {attempt}/{self.max_retries}): {e}")
                time.sleep(2 ** attempt)
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_err}")


class CareerGuidanceAgent:
    def __init__(self, llm: Optional[LLMClient] = None, memory: Optional[MemoryManager] = None):
        self.llm = llm or LLMClient()
        self.memory = memory or MemoryManager()

    def analyze_profile(self, profile: UserProfile) -> Dict[str, Any]:
        history_summary = self._summarize_history(profile)
        system = (
            "You are a career analysis expert. Analyze the user's skills, interests, "
            "education and experience. Identify strengths, gaps, and a brief personality/work-style "
            "inference useful for career matching. Respond ONLY in valid JSON with keys: "
            "'strengths' (list), 'gaps' (list), 'work_style' (string), 'summary' (string)."
        )
        user = json.dumps({
            "skills": profile.skills,
            "interests": profile.interests,
            "education": profile.education,
            "experience_years": profile.experience_years,
            "past_interaction_summary": history_summary,
        })
        raw = self.llm.complete(system, user, json_mode=True)
        return self._safe_json(raw, fallback={"strengths": [], "gaps": [], "work_style": "", "summary": ""})

    def suggest_careers(self, profile: UserProfile, analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        system = (
            "You are a career advisor. Based on the candidate analysis, suggest 3-5 suitable career paths. "
            "Avoid repeating careers the user has already explored unless strongly justified. "
            "Respond ONLY in valid JSON with key 'careers': a list of objects each with "
            "'title', 'why_fit' (string), 'match_score' (0-100 int), 'typical_skills_needed' (list)."
        )
        user = json.dumps({
            "analysis": analysis,
            "previously_suggested": self._previous_careers(profile),
        })
        raw = self.llm.complete(system, user, json_mode=True)
        data = self._safe_json(raw, fallback={"careers": []})
        careers = data.get("careers", [])
        careers.sort(key=lambda c: c.get("match_score", 0), reverse=True)
        return careers

    def recommend_resources(self, careers: List[Dict[str, Any]]) -> Dict[str, Any]:
        system = (
            "You are an education advisor. For each given career path, recommend 2-3 specific courses "
            "or certifications (real, well-known platforms like Coursera, edX, Google, AWS, etc.) "
            "with rough duration and cost tier (free/low/medium/high). "
            "Respond ONLY in valid JSON with key 'recommendations': a list matching input order, "
            "each object has 'career_title' and 'resources' (list of {name, provider, duration, cost_tier})."
        )
        user = json.dumps({"careers": [{"title": c["title"]} for c in careers]})
        raw = self.llm.complete(system, user, json_mode=True)
        return self._safe_json(raw, fallback={"recommendations": []})

    def build_roadmap(self, profile: UserProfile, analysis: Dict[str, Any],
                       top_career: Dict[str, Any]) -> Dict[str, Any]:
        system = (
            "You are a learning roadmap planner. Create a phased, actionable roadmap (3-4 phases) "
            "for the user to transition into the given target career, accounting for their current "
            "skill gaps. Each phase should have a duration estimate, goals, and key activities. "
            "Respond ONLY in valid JSON with keys: 'target_career', 'total_duration_estimate', "
            "'phases' (list of {phase_name, duration, goals (list), activities (list)})."
        )
        user = json.dumps({
            "target_career": top_career,
            "current_skills": profile.skills,
            "gaps": analysis.get("gaps", []),
        })
        raw = self.llm.complete(system, user, json_mode=True)
        return self._safe_json(raw, fallback={"target_career": top_career.get("title", ""),
                                                "total_duration_estimate": "", "phases": []})

    def run(self, profile: UserProfile) -> Dict[str, Any]:
        logger.info(f"Running pipeline for user '{profile.user_id}'")

        analysis = self.analyze_profile(profile)
        logger.info("Step 1/4 complete: profile analyzed")

        careers = self.suggest_careers(profile, analysis)
        logger.info(f"Step 2/4 complete: {len(careers)} careers suggested")

        resources = self.recommend_resources(careers) if careers else {"recommendations": []}
        logger.info("Step 3/4 complete: resources recommended")

        roadmap = self.build_roadmap(profile, analysis, careers[0]) if careers else {}
        logger.info("Step 4/4 complete: roadmap built")

        result = {
            "analysis": analysis,
            "careers": careers,
            "resources": resources,
            "roadmap": roadmap,
        }

        self.memory.append_history(profile, {
            "type": "guidance_session",
            "top_careers": [c.get("title") for c in careers],
            "summary": analysis.get("summary", ""),
        })

        return result

    def _summarize_history(self, profile: UserProfile) -> str:
        if not profile.history:
            return "No prior sessions."
        recent = profile.history[-5:]
        lines = []
        for h in recent:
            if h.get("type") == "guidance_session":
                lines.append(f"- {h.get('timestamp','')}: explored {', '.join(h.get('top_careers', []))}")
        return "\n".join(lines) if lines else "No prior guidance sessions."

    def _previous_careers(self, profile: UserProfile) -> List[str]:
        seen = set()
        for h in profile.history:
            if h.get("type") == "guidance_session":
                seen.update(h.get("top_careers", []))
        return list(seen)

    @staticmethod
    def _safe_json(raw: str, fallback: Any) -> Any:
        try:
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`")
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:]
            return json.loads(cleaned)
        except (json.JSONDecodeError, TypeError):
            logger.error("Failed to parse LLM JSON output, using fallback")
            return fallback


def prompt_list(label: str) -> List[str]:
    raw = input(f"{label} (comma-separated): ").strip()
    return [x.strip() for x in raw.split(",") if x.strip()]


def print_report(result: Dict[str, Any]) -> None:
    print("\n" + "=" * 60)
    print("PROFILE ANALYSIS")
    print("=" * 60)
    a = result["analysis"]
    print(f"Summary: {a.get('summary','')}")
    print(f"Strengths: {', '.join(a.get('strengths', []))}")
    print(f"Gaps: {', '.join(a.get('gaps', []))}")
    print(f"Work style: {a.get('work_style','')}")

    print("\n" + "=" * 60)
    print("RECOMMENDED CAREERS")
    print("=" * 60)
    for c in result["careers"]:
        print(f"\n• {c.get('title')} (match: {c.get('match_score')}%)")
        print(f"  Why: {c.get('why_fit')}")
        print(f"  Key skills: {', '.join(c.get('typical_skills_needed', []))}")

    print("\n" + "=" * 60)
    print("COURSES & CERTIFICATIONS")
    print("=" * 60)
    for rec in result["resources"].get("recommendations", []):
        print(f"\n{rec.get('career_title')}:")
        for r in rec.get("resources", []):
            print(f"  - {r.get('name')} ({r.get('provider')}, {r.get('duration')}, cost: {r.get('cost_tier')})")

    print("\n" + "=" * 60)
    print("LEARNING ROADMAP")
    print("=" * 60)
    rm = result["roadmap"]
    print(f"Target: {rm.get('target_career')}  |  Total: {rm.get('total_duration_estimate')}")
    for phase in rm.get("phases", []):
        print(f"\n[{phase.get('phase_name')}] ({phase.get('duration')})")
        for g in phase.get("goals", []):
            print(f"  Goal: {g}")
        for act in phase.get("activities", []):
            print(f"  - {act}")


def main():
    print("=== AI Career Guidance Agent (Gemini) ===\n")

    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: Set the GEMINI_API_KEY environment variable before running.")
        return

    user_id = input("Enter your user ID (used to save your profile/history): ").strip() or "default_user"

    memory = MemoryManager()
    profile = memory.load(user_id)

    if profile.skills:
        print(f"\nWelcome back! Loaded existing profile with {len(profile.history)} past session(s).")
        update = input("Update your skills/interests? (y/n): ").strip().lower()
        if update == "y":
            profile.skills = prompt_list("Skills")
            profile.interests = prompt_list("Interests")
            profile.education = input("Education (e.g. BS Computer Science): ").strip()
            profile.experience_years = int(input("Years of experience: ").strip() or 0)
            memory.save(profile)
    else:
        profile.skills = prompt_list("Skills")
        profile.interests = prompt_list("Interests")
        profile.education = input("Education (e.g. BS Computer Science): ").strip()
        profile.experience_years = int(input("Years of experience: ").strip() or 0)
        memory.save(profile)

    agent = CareerGuidanceAgent(memory=memory)
    result = agent.run(profile)
    print_report(result)


if __name__ == "__main__":
    main()