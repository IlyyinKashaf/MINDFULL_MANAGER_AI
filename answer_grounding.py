import re
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# LangSmith
from langsmith.run_helpers import traceable

@dataclass
class GroundingScore:
    """Score for answer grounding"""
    overall_score: float
    factual_accuracy: float
    source_coverage: float
    hallucination_risk: float
    missing_citations: List[str]
    unsupported_claims: List[str]

class AnswerGroundingChecker:
    """Check if answers are grounded in sources"""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.tfidf = TfidfVectorizer(stop_words='english')

    @traceable(name="check_grounding", run_type="chain")
    def check(self,
              answer: str,
              sources: List[str],
              query: str) -> GroundingScore:
        """
        Check if answer is grounded in sources
        """

        # Split answer into claims/sentences
        claims = self._extract_claims(answer)

        # Check each claim against sources
        supported_claims = []
        unsupported_claims = []
        source_usage = {i: False for i in range(len(sources))}

        for claim in claims:
            supported, used_sources = self._check_claim(claim, sources)

            if supported:
                supported_claims.append(claim)
                for idx in used_sources:
                    source_usage[idx] = True
            else:
                unsupported_claims.append(claim)

        # Calculate scores
        factual_accuracy = len(supported_claims) / max(len(claims), 1)
        source_coverage = sum(source_usage.values()) / max(len(sources), 1)

        # Hallucination risk (inverse of factual accuracy)
        hallucination_risk = 1 - factual_accuracy

        # Find missing citations
        missing_citations = self._find_missing_citations(answer, sources)

        # Overall score (weighted average)
        overall_score = (
            0.5 * factual_accuracy +
            0.3 * source_coverage +
            0.2 * (1 - hallucination_risk)
        )

        return GroundingScore(
            overall_score=overall_score,
            factual_accuracy=factual_accuracy,
            source_coverage=source_coverage,
            hallucination_risk=hallucination_risk,
            missing_citations=missing_citations,
            unsupported_claims=unsupported_claims
        )

    def _extract_claims(self, text: str) -> List[str]:
        """Extract individual claims from answer"""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    def _check_claim(self,
                     claim: str,
                     sources: List[str]) -> Tuple[bool, List[int]]:
        """Check if claim is supported by any source"""

        if len(sources) == 0:
            return False, []

        try:
            # Vectorize claim and sources
            vectors = self.tfidf.fit_transform([claim] + sources)
            claim_vector = vectors[0:1]
            source_vectors = vectors[1:]

            # Calculate similarities
            similarities = cosine_similarity(claim_vector, source_vectors)[0]

            # Find sources above threshold
            supported_sources = [i for i, sim in enumerate(similarities) if sim > self.threshold]

            return len(supported_sources) > 0, supported_sources

        except:
            # Fallback to simple word overlap
            claim_words = set(claim.lower().split())
            max_overlap = 0
            best_source = -1

            for i, source in enumerate(sources):
                source_words = set(source.lower().split())
                overlap = len(claim_words.intersection(source_words))

                if overlap > max_overlap:
                    max_overlap = overlap
                    best_source = i

            # Require at least 30% word overlap
            threshold = 0.3 * len(claim_words)
            return max_overlap > threshold, [best_source] if best_source >= 0 else []

    def _find_missing_citations(self, answer: str, sources: List[str]) -> List[str]:
        """Find statements that need citations"""
        # Look for citation markers [1], [2], etc.
        citation_pattern = r'\[\d+\]'
        citations_found = re.findall(citation_pattern, answer)

        # Statements without citations
        segments = re.split(citation_pattern, answer)
        missing_citations = []

        for segment in segments:
            segment = segment.strip()
            if len(segment) > 50 and not re.search(r'\[\d+\]', segment):
                missing_citations.append(segment[:100] + "...")

        return missing_citations

class GroundingEnforcer:
    """Enforce grounding in responses"""

    def __init__(self, checker: AnswerGroundingChecker, min_score: float = 0.7):
        self.checker = checker
        self.min_score = min_score

    @traceable(name="enforce_grounding", run_type="chain")
    def enforce(self,
                answer: str,
                sources: List[str],
                query: str) -> Tuple[str, GroundingScore]:
        """
        Enforce grounding and improve if needed
        """

        # Check current grounding
        score = self.checker.check(answer, sources, query)

        if score.overall_score >= self.min_score:
            return answer, score

        # Try to improve grounding
        improved_answer = self._improve_grounding(answer, sources, score)

        # Recheck improved answer
        new_score = self.checker.check(improved_answer, sources, query)

        return improved_answer, new_score

    def _improve_grounding(self,
                          answer: str,
                          sources: List[str],
                          score: GroundingScore) -> str:
        """Improve answer grounding"""

        improved = answer

        # Add citations for missing ones
        if score.missing_citations:
            improved += "\n\n[Sources: The answer above is based on the provided documents.]"

        # Remove unsupported claims
        if score.unsupported_claims:
            improved += "\n\nNote: Some statements may not be directly supported by the sources."

        return improved

def main():
    """Test answer grounding"""

    checker = AnswerGroundingChecker(threshold=0.3)
    enforcer = GroundingEnforcer(checker, min_score=0.7)

    # Example
    sources = [
        "Workplace culture includes shared values and behaviors in an organization.",
        "Employee health can be affected by workplace stress and environment.",
        "Good management practices improve productivity and job satisfaction."
    ]

    answer = "Workplace culture affects employee health through stress. Good management helps productivity."

    # Check grounding
    score = checker.check(answer, sources, "How does workplace culture affect health?")

    print("🔍 GROUNDING CHECK")
    print("="*50)
    print(f"Overall Score: {score.overall_score:.2f}")
    print(f"Factual Accuracy: {score.factual_accuracy:.2f}")
    print(f"Source Coverage: {score.source_coverage:.2f}")
    print(f"Hallucination Risk: {score.hallucination_risk:.2f}")

    if score.unsupported_claims:
        print(f"\nUnsupported Claims: {score.unsupported_claims}")

    # Enforce grounding
    improved, new_score = enforcer.enforce(answer, sources, "test query")

    print(f"\n📝 Improved Answer:")
    print(improved)

if __name__ == "__main__":
    main()